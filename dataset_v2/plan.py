"""Plans: building (per-rank fragments + rank-0 concatenation), writing and loading (design §11).

Also holds the key and caption helpers shared by caching and planning (§7.1, §9.4).
"""
import datetime
import json
import math
import os
import random

import numpy as np
import pyarrow as pa

from .buckets import KIND_FREE, target_rules
from .config import DirectoryConfig
from .keys import h128, keys_to_hilo
from .scan import Manifest, ManifestRow, listing_dir, load_manifest
from .store import NO_PACK, STATUS_OK, STATUS_SKIPPED, KeyIndex, read_arrow, write_arrow

PLAN_VERSION = 1


class DatasetNotCachedError(RuntimeError):
    pass


# ---------------------------------------------------------------- captions and keys


def process_captions(raw_captions, item_path: str, d: DirectoryConfig) -> list[str]:
    caps = list(raw_captions)
    if d.tag_shuffle_variants > 0:
        out = []
        for j, c in enumerate(caps):
            tags = c.split(d.tag_shuffle_delimiter)
            for v in range(d.tag_shuffle_variants):
                t = list(tags)
                random.Random(int.from_bytes(h128('tags', item_path, j, v)[:8], 'little')).shuffle(t)
                out.append(d.tag_shuffle_delimiter.join(t))
        caps = out
    return [d.caption_prefix + c for c in caps]


def item_captions(row: ManifestRow, d: DirectoryConfig) -> list[str] | None:
    """Processed captions, or None if the item is skipped (no caption source and skip_empty_caption)."""
    raw = row.raw_captions
    if not raw:
        if d.skip_empty_caption:
            return None
        raw = ['']
    return process_captions(raw, row.path, d)


def latent_key(latent_fp: str, row: ManifestRow, rule) -> bytes:
    key = ['latent', latent_fp, row.revision, list(row.ref_revisions), row.mask_revision, rule.key]
    # Added only when it applies, so that other latents keep their key.
    if rule.ref_sizing is not None and row.ref_revisions:
        key.append(rule.ref_sizing.key())
    return h128(*key)


def te_key(te, caption: str, is_video: bool, ref_revisions=(), size=None) -> bytes:
    ref_part = (list(ref_revisions), te.ref_sizing.key()) if te.uses_refs else ()
    res_part = tuple(int(x) for x in size) if te.depends_on_resolution else ()
    return h128('te', te.fingerprint, caption, bool(is_video), ref_part, res_part)


def empty_te_key(te, is_video: bool) -> bytes:
    """Resolution-free empty-caption record (not defined for depends_on_resolution encoders)."""
    assert not te.depends_on_resolution
    return te_key(te, '', is_video, (), None)


# ---------------------------------------------------------------- paths and fingerprints


def model_dir(d: DirectoryConfig, spec) -> str:
    return os.path.join(d.cache_dir, spec.model_name)


def latent_store_dir(d: DirectoryConfig, spec) -> str:
    return os.path.join(model_dir(d, spec), 'latents')


def te_store_dir(d: DirectoryConfig, spec, i: int) -> str:
    return os.path.join(model_dir(d, spec), f'te_{i}_{spec.text_encoders[i].name}')


def dir_plan_settings(d: DirectoryConfig):
    s = (d.mode, [list(r) for r in d.resolutions], list(d.ars), list(d.frame_buckets), [list(b) for b in d.size_buckets],
            d.video_clip_mode, list(d.caption_settings()), d.caption_dropout > 0)
    # Added only when it applies, so that other plans keep their fingerprint.
    if not math.isinf(d.skip_ar_above):
        s += (d.skip_ar_above,)
    if d.ref_sizing is not None:
        s += (('ref_sizing', d.ref_sizing.key()),)
    return s


def plan_fingerprint(d: DirectoryConfig, manifest_id: str, spec) -> str:
    te_fps = [te.fingerprint for _, te in spec.cached_text_encoders()]
    return h128('plan', manifest_id, dir_plan_settings(d), spec.latent_fingerprint, te_fps, PLAN_VERSION).hex()


def plan_dir(d: DirectoryConfig, spec, plan_fp: str) -> str:
    return os.path.join(model_dir(d, spec), 'plans', plan_fp)


# ---------------------------------------------------------------- fragment building (per rank)


class FragmentBuilder:
    """Joins one rank's item partition of one directory with the merged stores."""

    def __init__(self, d: DirectoryConfig, spec, latent_index: KeyIndex, te_indexes: dict):
        self.d = d
        self.spec = spec
        self.rules = target_rules(d, spec.rounding)
        self.latent_index = latent_index
        self.te_indexes = te_indexes          # te index i -> KeyIndex
        self.tes = spec.cached_text_encoders()
        self.dropout = d.caption_dropout > 0
        self.items = {k: [] for k in ('item_idx', 'weight', 'is_video')}
        self.media = {k: [] for k in ('item_idx', 'res_idx', 'kind', 'w', 'h', 'frames', 'area', 'pack_id', 'offset',
                                      'length', 'has_mask', 'n_examples')}
        self.examples = {'item_idx': [], 'res_idx': [], 'cap_j': []}
        for i, _ in self.tes:
            for p in ('', 'u'):
                if p == 'u' and not self.dropout:
                    continue
                for c in ('pid', 'off', 'len'):
                    self.examples[f'te{i}{p}_{c}'] = []
        self.captions = {'item_idx': [], 'cap_j': [], 'text': []}
        self.skipped_keys = []         # latent keys of skipped entries
        self.counts = {'no_caption': 0, 'te_skipped': 0, 'all_entries_skipped': 0, 'extreme_ar': 0}

    def _locate(self, index: KeyIndex, keys, what):
        rows = index.locate_keys(keys)
        if (rows < 0).any():
            bad = keys[int(np.nonzero(rows < 0)[0][0])]
            raise RuntimeError(f'plan building: {what} key {bad.hex()} missing from the store for {self.d.name()}. '
                               'This is a bug: the caching passes should have produced it.')
        return rows

    def add_rows(self, rows: list[ManifestRow]):
        spec, li = self.spec, self.latent_index
        cand = []
        lkeys = []
        for row in rows:
            caps = item_captions(row, self.d)
            if caps is None:
                self.counts['no_caption'] += 1
                continue
            cand.append((row, caps))
            for rule in self.rules:
                lkeys.append(latent_key(spec.latent_fingerprint, row, rule))
        if not cand:
            return
        lrows = self._locate(li, lkeys, 'latent')
        status = li.col('status')[lrows]
        W, H, Fr = li.col('w')[lrows], li.col('h')[lrows], li.col('frames')[lrows]
        SW, SH = li.col('src_w')[lrows], li.col('src_h')[lrows]
        P, O, L, M = li.col('pack_id')[lrows], li.col('offset')[lrows], li.col('length')[lrows], li.col('has_mask')[lrows]
        nr = len(self.rules)

        # TE keys for all candidate examples.
        per_item = []
        te_keys = {i: [] for i, _ in self.tes}
        te_ukeys = {i: [] for i, _ in self.tes}
        for n, (row, caps) in enumerate(cand):
            ents = []
            for r in range(nr):
                k = n * nr + r
                if status[k] == STATUS_SKIPPED:
                    self.skipped_keys.append(lkeys[k])
                    continue
                # Checked here and not when caching the latents, so that changing the limit doesn't recompute them.
                sw, sh = int(SW[k]), int(SH[k])
                if max(sw, sh) / min(sw, sh) > self.d.skip_ar_above:
                    self.counts['extreme_ar'] += 1
                    continue
                ents.append((r, k))
            if not ents:
                self.counts['all_entries_skipped'] += 1
                per_item.append(None)
                continue
            per_item.append(ents)
            for r, k in ents:
                size = (int(W[k]), int(H[k]), int(Fr[k]))
                for i, te in self.tes:
                    for c in caps:
                        te_keys[i].append(te_key(te, c, row.is_video, row.ref_revisions, size))
                    if self.dropout:
                        te_ukeys[i].append(te_key(te, '', row.is_video, row.ref_revisions, size))
        te_loc = {}
        for i, _ in self.tes:
            idx = self.te_indexes[i]
            rws = self._locate(idx, te_keys[i], f'text encoder {i}')
            urws = self._locate(idx, te_ukeys[i], f'text encoder {i} uncond') if self.dropout else None
            te_loc[i] = (idx, rws, urws)

        te_pos = {i: 0 for i, _ in self.tes}
        te_upos = {i: 0 for i, _ in self.tes}
        for (row, caps), ents in zip(cand, per_item):
            if ents is None:
                continue
            # Gather TE rows for this item; drop the item if any TE record was skipped (e.g. a ref failed to decode).
            item_te = []
            bad = False
            for r, k in ents:
                per_ent = {}
                for i, _ in self.tes:
                    idx, rws, urws = te_loc[i]
                    sl = rws[te_pos[i]:te_pos[i] + len(caps)]
                    te_pos[i] += len(caps)
                    u = None
                    if self.dropout:
                        u = urws[te_upos[i]]
                        te_upos[i] += 1
                    if (idx.col('status')[sl] != STATUS_OK).any() or (u is not None and idx.col('status')[u] != STATUS_OK):
                        bad = True
                    per_ent[i] = (sl, u)
                item_te.append(per_ent)
            if bad:
                self.counts['te_skipped'] += 1
                continue
            self.items['item_idx'].append(row.item_idx)
            self.items['weight'].append(row.weight)
            self.items['is_video'].append(row.is_video)
            for j, c in enumerate(caps):
                self.captions['item_idx'].append(row.item_idx)
                self.captions['cap_j'].append(j)
                self.captions['text'].append(c)
            for (r, k), per_ent in zip(ents, item_te):
                rule = self.rules[r]
                m = self.media
                m['item_idx'].append(row.item_idx)
                m['res_idx'].append(r)
                m['kind'].append(KIND_FREE if rule.mode == 'free' else 0)
                m['w'].append(int(W[k]))
                m['h'].append(int(H[k]))
                m['frames'].append(int(Fr[k]))
                m['area'].append(rule.area)
                m['pack_id'].append(int(P[k]))
                m['offset'].append(int(O[k]))
                m['length'].append(int(L[k]))
                m['has_mask'].append(bool(M[k]))
                m['n_examples'].append(len(caps))
                ex = self.examples
                for j in range(len(caps)):
                    ex['item_idx'].append(row.item_idx)
                    ex['res_idx'].append(r)
                    ex['cap_j'].append(j)
                    for i, _ in self.tes:
                        idx, _, _ = te_loc[i]
                        sl, u = per_ent[i]
                        tr = int(sl[j])
                        ex[f'te{i}_pid'].append(int(idx.col('pack_id')[tr]))
                        ex[f'te{i}_off'].append(int(idx.col('offset')[tr]))
                        ex[f'te{i}_len'].append(int(idx.col('length')[tr]))
                        if self.dropout:
                            ex[f'te{i}u_pid'].append(int(idx.col('pack_id')[u]))
                            ex[f'te{i}u_off'].append(int(idx.col('offset')[u]))
                            ex[f'te{i}u_len'].append(int(idx.col('length')[u]))

    def tables(self) -> dict:
        def tbl(cols):
            return pa.table({
                k: pa.array(v, pa.large_string()) if k == 'text'
                else (pa.array(v) if v else pa.array([], type=pa.int64()))
                for k, v in cols.items()
            })
        return {'items': tbl(self.items), 'media': tbl(self.media), 'examples': tbl(self.examples),
                'captions': tbl(self.captions)}


def write_fragment(storage, pdir: str, rank: int, fb: FragmentBuilder):
    fdir = os.path.join(pdir, 'fragments')
    for name, t in fb.tables().items():
        write_arrow(storage, os.path.join(fdir, f'rank{rank}.{name}.arrow'), t)
    stats = {'counts': fb.counts, 'skipped_keys': [k.hex() for k in fb.skipped_keys]}
    storage.write_atomic(os.path.join(fdir, f'rank{rank}.stats.json'), json.dumps(stats).encode())


def _np(t: pa.Table, c, dtype=None):
    a = t.column(c).to_numpy() if t.num_rows else np.zeros(0, dtype or np.int64)
    return a.astype(dtype) if dtype is not None else a


def _concat(tables):
    tables = [t for t in tables if t.num_rows]
    if not tables:
        return None
    return pa.concat_tables([t.cast(tables[0].schema) for t in tables])


def concat_fragments(storage, d: DirectoryConfig, spec, plan_fp: str, manifest: Manifest, world: int,
                     latent_index: KeyIndex, te_indexes: dict, skip_reasons: dict | None = None) -> dict:
    """Rank 0: concatenate fragments in item order, write the plan tables, then plan.json last. Returns stats."""
    pdir = plan_dir(d, spec, plan_fp)
    fdir = os.path.join(pdir, 'fragments')
    parts = {n: [read_arrow(os.path.join(fdir, f'rank{r}.{n}.arrow')) for r in range(world)]
             for n in ('items', 'media', 'examples', 'captions')}
    counts = {}
    skipped_keys = []
    for r in range(world):
        with open(os.path.join(fdir, f'rank{r}.stats.json')) as f:
            s = json.load(f)
        for k, v in s['counts'].items():
            counts[k] = counts.get(k, 0) + v
        skipped_keys.extend(s['skipped_keys'])
    tes = spec.cached_text_encoders()
    dropout = d.caption_dropout > 0

    items = _concat(parts['items'])
    media = _concat(parts['media'])
    examples = _concat(parts['examples'])
    captions = _concat(parts['captions'])
    n_items = 0 if items is None else items.num_rows

    out = {}
    if n_items == 0:
        out['items'] = pa.table({'item_idx': pa.array([], pa.uint64()), 'weight': pa.array([], pa.float32()),
                                 'media_start': pa.array([], pa.uint64()), 'media_count': pa.array([], pa.uint16()),
                                 'is_video': pa.array([], pa.bool_())})
        out['media_entries'] = pa.table({c: pa.array([], t) for c, t in MEDIA_SCHEMA})
        ex_cols = {'media_row': pa.array([], pa.uint64()), 'caption_row': pa.array([], pa.uint64())}
        for i, _ in tes:
            ex_cols[f'te{i}_row'] = pa.array([], pa.uint64())
            if dropout:
                ex_cols[f'te{i}_uncond_row'] = pa.array([], pa.uint64())
        out['examples'] = pa.table(ex_cols)
        out['captions'] = pa.table({'text': pa.array([], pa.large_string())})
        te_records = {i: (np.zeros(0, np.uint32), np.zeros(0, np.uint64), np.zeros(0, np.uint32)) for i, _ in tes}
        lat_packs = []
        te_pack_names = {i: [] for i, _ in tes}
    else:
        it_idx = _np(items, 'item_idx', np.int64)
        io = np.argsort(it_idx, kind='stable')
        it_idx = it_idx[io]
        m_item = _np(media, 'item_idx', np.int64)
        m_res = _np(media, 'res_idx', np.int64)
        mo = np.lexsort((m_res, m_item))
        m_item, m_res = m_item[mo], m_res[mo]
        nres = int(m_res.max()) + 1 if len(m_res) else 1
        e_item = _np(examples, 'item_idx', np.int64)
        e_res = _np(examples, 'res_idx', np.int64)
        e_cap = _np(examples, 'cap_j', np.int64)
        eo = np.lexsort((e_cap, e_res, e_item))
        e_item, e_res, e_cap = e_item[eo], e_res[eo], e_cap[eo]
        c_item = _np(captions, 'item_idx', np.int64)
        c_cap = _np(captions, 'cap_j', np.int64)
        co = np.lexsort((c_cap, c_item))
        c_item, c_cap = c_item[co], c_cap[co]
        ncap = int(c_cap.max()) + 1 if len(c_cap) else 1

        m_key = m_item * nres + m_res
        e_mkey = e_item * nres + e_res
        media_row = np.searchsorted(m_key, e_mkey)
        caption_row = np.searchsorted(c_item * ncap + c_cap, e_item * ncap + e_cap)
        item_row = np.searchsorted(it_idx, m_item)
        media_start = np.searchsorted(m_item, it_idx, 'left')
        media_count = np.searchsorted(m_item, it_idx, 'right') - media_start
        example_start = np.searchsorted(e_mkey, m_key, 'left')
        example_count = np.searchsorted(e_mkey, m_key, 'right') - example_start
        if media_count.max(initial=0) > 0xFFFF:
            raise RuntimeError('too many media entries per item')

        # latent pack table (only referenced packs)
        m_pid = _np(media, 'pack_id', np.int64)[mo]
        used = np.unique(m_pid[m_pid != NO_PACK])
        lat_packs = [latent_index.packs[int(p)] for p in used]
        remap = {int(p): i for i, p in enumerate(used)}
        m_pid_plan = np.array([remap.get(int(p), NO_PACK) for p in m_pid], np.uint32) if len(m_pid) else np.zeros(0, np.uint32)

        out['items'] = pa.table({
            'item_idx': pa.array(it_idx.astype(np.uint64)),
            'weight': pa.array(_np(items, 'weight', np.float32)[io]),
            'media_start': pa.array(media_start.astype(np.uint64)),
            'media_count': pa.array(media_count.astype(np.uint16)),
            'is_video': pa.array(_np(items, 'is_video', bool)[io]),
        })
        mcols = {
            'item_row': item_row.astype(np.uint64), 'res_idx': m_res.astype(np.uint16),
            'bucket_kind': _np(media, 'kind', np.uint8)[mo], 'w': _np(media, 'w', np.uint32)[mo],
            'h': _np(media, 'h', np.uint32)[mo], 'frames': _np(media, 'frames', np.uint32)[mo],
            'bucket_area': _np(media, 'area', np.uint32)[mo], 'pack_id': m_pid_plan,
            'offset': _np(media, 'offset', np.uint64)[mo], 'length': _np(media, 'length', np.uint32)[mo],
            'has_mask': _np(media, 'has_mask', bool)[mo], 'example_start': example_start.astype(np.uint64),
            'example_count': example_count.astype(np.uint32),
        }
        out['media_entries'] = pa.table({c: pa.array(mcols[c], t) for c, t in MEDIA_SCHEMA})
        ex_cols = {'media_row': pa.array(media_row.astype(np.uint64)), 'caption_row': pa.array(caption_row.astype(np.uint64))}
        te_records = {}
        te_pack_names = {}
        for i, _ in tes:
            pid = _np(examples, f'te{i}_pid', np.int64)[eo]
            off = _np(examples, f'te{i}_off', np.int64)[eo]
            ln = _np(examples, f'te{i}_len', np.int64)[eo]
            n = len(pid)
            if dropout:
                pid = np.concatenate([pid, _np(examples, f'te{i}u_pid', np.int64)[eo]])
                off = np.concatenate([off, _np(examples, f'te{i}u_off', np.int64)[eo]])
                ln = np.concatenate([ln, _np(examples, f'te{i}u_len', np.int64)[eo]])
            trip = np.stack([pid, off, ln], 1)
            uniq, inv = np.unique(trip, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            used = np.unique(uniq[:, 0])
            names = [te_indexes[i].packs[int(p)] for p in used]
            rm = {int(p): j for j, p in enumerate(used)}
            te_records[i] = (np.array([rm[int(p)] for p in uniq[:, 0]], np.uint32), uniq[:, 1].astype(np.uint64),
                             uniq[:, 2].astype(np.uint32))
            te_pack_names[i] = names
            ex_cols[f'te{i}_row'] = pa.array(inv[:n].astype(np.uint64))
            if dropout:
                ex_cols[f'te{i}_uncond_row'] = pa.array(inv[n:].astype(np.uint64))
        out['examples'] = pa.table(ex_cols)
        out['captions'] = pa.table({'text': captions.column('text').take(pa.array(co))})

    for i, _ in tes:
        p, o, l = te_records[i]
        out[f'te{i}_records'] = pa.table({'pack_id': pa.array(p, pa.uint32()), 'offset': pa.array(o, pa.uint64()),
                                          'length': pa.array(l, pa.uint32())})

    # Resolution-free empty-caption records, for get_uncond_record.
    uncond = {}
    vids = set(out['items'].column('is_video').to_pylist()) if n_items else set()
    for i, te in tes:
        if te.depends_on_resolution:
            continue
        idx = te_indexes[i]
        u = {}
        for v in sorted(vids):
            r = int(idx.locate_keys([empty_te_key(te, v)])[0])
            if r < 0:
                raise RuntimeError(f'empty-caption record missing for text encoder {i} (bug)')
            name = idx.packs[int(idx.col('pack_id')[r])]
            if name not in te_pack_names[i]:
                te_pack_names[i].append(name)
            u['video' if v else 'image'] = [te_pack_names[i].index(name), int(idx.col('offset')[r]), int(idx.col('length')[r])]
        uncond[f'te{i}'] = u

    for name, t in out.items():
        write_arrow(storage, os.path.join(pdir, f'{name}.arrow'), t)
    by_reason = {}
    for k in skipped_keys:
        r = (skip_reasons or {}).get(k, 'unknown').split(':')[0]
        by_reason[r] = by_reason.get(r, 0) + 1
    n_extreme_ar = counts.pop('extreme_ar', 0)
    if n_extreme_ar:
        by_reason['extreme_ar'] = n_extreme_ar
    meta = {
        'plan_fp': plan_fp,
        'manifest_id': manifest.manifest_id,
        'counts': {'items': n_items, 'media_entries': out['media_entries'].num_rows, 'examples': out['examples'].num_rows,
                   **counts, 'skipped_entries': len(skipped_keys) + n_extreme_ar, 'skipped_by_reason': by_reason},
        'packs': {'latents': lat_packs, **{f'te{i}': te_pack_names[i] for i, _ in tes}},
        'uncond': uncond,
        'created': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'code_version': PLAN_VERSION,
    }
    storage.write_atomic(os.path.join(pdir, 'plan.json'), json.dumps(meta, indent=1).encode())
    storage.delete(fdir)
    return {'meta': meta, 'skipped_keys': skipped_keys}


MEDIA_SCHEMA = [
    ('item_row', pa.uint64()), ('res_idx', pa.uint16()), ('bucket_kind', pa.uint8()), ('w', pa.uint32()),
    ('h', pa.uint32()), ('frames', pa.uint32()), ('bucket_area', pa.uint32()), ('pack_id', pa.uint32()),
    ('offset', pa.uint64()), ('length', pa.uint32()), ('has_mask', pa.bool_()), ('example_start', pa.uint64()),
    ('example_count', pa.uint32()),
]


# ---------------------------------------------------------------- loading (training)


class Plan:
    def __init__(self, d: DirectoryConfig, spec, manifest: Manifest, pdir: str, meta: dict):
        self.d = d
        self.spec = spec
        self.manifest = manifest
        self.dir = pdir
        self.meta = meta
        self.plan_fp = meta['plan_fp']
        self.items = read_arrow(os.path.join(pdir, 'items.arrow'))
        self.media = read_arrow(os.path.join(pdir, 'media_entries.arrow'))
        self.examples = read_arrow(os.path.join(pdir, 'examples.arrow'))
        self.captions = read_arrow(os.path.join(pdir, 'captions.arrow'))
        self.te_records = {}
        self.te_pack_paths = {}
        self.latent_pack_paths = [os.path.join(latent_store_dir(d, spec), 'packs', n) for n in meta['packs']['latents']]
        for i, _ in spec.cached_text_encoders():
            self.te_records[i] = read_arrow(os.path.join(pdir, f'te{i}_records.arrow'))
            self.te_pack_paths[i] = [os.path.join(te_store_dir(d, spec, i), 'packs', n) for n in meta['packs'][f'te{i}']]

    def all_pack_paths(self):
        out = list(self.latent_pack_paths)
        for v in self.te_pack_paths.values():
            out.extend(v)
        return out


def load_plan(d: DirectoryConfig, spec, manifest: Manifest | None = None) -> Plan:
    """Training-time load: no hashing beyond the plan fingerprint. Raises DatasetNotCachedError if missing/stale."""
    hint = 'dataset not fully cached for this config; run `python cache_dataset.py --config <training config>`'
    if manifest is None:
        manifest = load_manifest(d)
    if manifest is None:
        raise DatasetNotCachedError(f'{d.name()}: no listing found. {hint}')
    fp = plan_fingerprint(d, manifest.manifest_id, spec)
    pdir = plan_dir(d, spec, fp)
    pj = os.path.join(pdir, 'plan.json')
    if not os.path.exists(pj):
        raise DatasetNotCachedError(f'{d.name()}: no plan for the current config (plan {fp}). {hint}')
    with open(pj) as f:
        meta = json.load(f)
    plan = Plan(d, spec, manifest, pdir, meta)
    for p in plan.all_pack_paths():
        if not os.path.exists(p):
            raise DatasetNotCachedError(f'{d.name()}: pack file {p} referenced by plan {fp} is missing. {hint}')
    return plan
