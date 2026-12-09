"""Read-only, current-block training boundary over the immutable catalog.

The SQL block filter prevents traversing older train artifacts. Caller-supplied
records are checked against bounded canonical metadata before underlying load;
changing a block field cannot smuggle an old artifact into a training batch.
Nontrain references remain available for the existing validation baseline path.
No arrays are cached/copied here and no storage is written by this module.
"""
from copy import deepcopy
import hashlib
import re
from . import SCHEMA, STORAGE_SCHEMA
from .blocks import block_for_case
from .io import fingerprint

SPLITS = ('train', 'validation', 'test')


def _block(value):
    if not isinstance(value, str) or not re.fullmatch(r'train-[0-9]{5}', value):
        raise ValueError('current training scope requires a train block ID')
    return value


def _generation(value, maximum=1):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise ValueError('generation request would leave the current block phase')
    return value


def _record_key(row):
    return row['split'], row['case_id'], row['generation']


def _record_digest(row):
    # A physical location can move through the artifact registry. Its logical
    # identity/content may not change while a completed phase is being read.
    return fingerprint({key: value for key, value in row.items() if key != 'path'})


class BlockCatalogView:
    """At most one block's gen0 or gen0+1 train records; val/test read-only.

    ``data_identity()`` defaults to TRAIN only, so validation/test metadata do
    not enter training identity unless explicitly requested. ``split=`` is a
    convenience alias for ``splits=(...)``. An explicit lower generation is
    permitted for first-block scaler fitting; broadening the phase is rejected.
    """
    is_block_catalog_view = True

    def __init__(self, catalog, block_id, maximum_generation):
        self.base_catalog = catalog
        self.block_id = _block(block_id)
        self.maximum_generation = _generation(maximum_generation)
        self.run_root = catalog.run_root
        self.root = getattr(catalog, 'root', self.run_root)
        self.artifacts = catalog.artifacts
        self._canonical = {}
        self._known_ids = {split:set() for split in SPLITS}
        self._indexed_queries = set()

    def _limit(self, maximum_generation):
        return self.maximum_generation if maximum_generation is None else _generation(maximum_generation, self.maximum_generation)

    def _check(self, row, split=None, maximum_generation=None):
        if not isinstance(row, dict) or row.get('schema') != SCHEMA or row.get('storage_schema') != STORAGE_SCHEMA:
            raise ValueError('old/incompatible block catalog record')
        actual = row.get('split')
        if actual not in SPLITS or (split is not None and actual != split):
            raise ValueError('catalog record crossed its requested split')
        if row.get('status') != 'complete' or not isinstance(row.get('case_id'), str) or not row['case_id']:
            raise ValueError('completed catalog record with explicit case ID required')
        generation = _generation(row.get('generation'), self._limit(maximum_generation))
        if actual == 'train':
            if row.get('block_id') != self.block_id:
                raise ValueError('record belongs to another train block; previous-block replay is forbidden')
        elif generation != 0 or not isinstance(row.get('block_id'), str) or not re.fullmatch(re.escape(actual)+r'-[0-9]{5}', row['block_id']):
            raise ValueError('nontrain baseline must be generation0 in its own split block')
        if row.get('data_role', 'collection') != 'collection':
            raise ValueError('evaluation traces cannot be training/baseline catalog records')
        return row

    def _remember(self, row):
        row = deepcopy(row)
        key = _record_key(row)
        prior = self._canonical.get(key)
        if prior is not None and _record_digest(prior) != _record_digest(row):
            raise ValueError('completed canonical catalog metadata changed during block use')
        limit = 2000 if row['split']=='train' else 100
        known = self._known_ids[row['split']]
        if row['case_id'] not in known and len(known)>=limit:
            raise ValueError('catalog exceeded bounded current-block/nontrain case metadata')
        known.add(row['case_id'])
        self._canonical[key] = row
        return deepcopy(row)

    def iter_refs(self, split=None, maximum_generation=None, block_id=None):
        limit = self._limit(maximum_generation)
        if split is not None and split not in SPLITS:
            raise ValueError('unknown split')
        if block_id is not None:
            if split == 'train' and block_id != self.block_id:
                raise ValueError('cannot request another train block through this view')
            if split is None or (split != 'train' and not re.fullmatch(re.escape(split)+r'-[0-9]{5}', str(block_id))):
                raise ValueError('explicit block selection requires the matching split')
        requested = SPLITS if split is None else (split,)
        for selected in requested:
            query_block = self.block_id if selected == 'train' else block_id
            query_generation = limit if selected == 'train' else 0
            seen = set()
            for row in self.base_catalog.iter_refs(split=selected, maximum_generation=query_generation, block_id=query_block):
                self._check(row, selected, limit)
                key = _record_key(row)
                if key in seen:
                    raise ValueError('duplicate case/generation in current block catalog')
                seen.add(key)
                yield self._remember(row)
            self._indexed_queries.add((selected, query_generation, query_block))

    def _find(self, case_id, generation, preferred_split=None):
        if not isinstance(case_id, str) or not case_id:
            raise ValueError('explicit case ID required')
        generation = _generation(generation, self.maximum_generation)
        candidates = (preferred_split,) if preferred_split is not None else SPLITS
        for split in candidates:
            key = (split, case_id, generation)
            if key in self._canonical:
                return deepcopy(self._canonical[key])
        # Only selected-block metadata is queried for train. We never call the
        # unscoped underlying lookup, which could resolve an old train artifact.
        for split in candidates:
            if split != 'train' and generation:
                continue
            query_block = self.block_id if split=='train' else None
            indexed = any(s==split and limit>=generation and block==query_block
                          for s,limit,block in self._indexed_queries)
            if not indexed:
                # Finish this bounded metadata scan once. In particular, each
                # validation lookup must not rehash/revisit the2,000 train
                # episodes before finding its nontrain baseline.
                for _ in self.iter_refs(split=split, maximum_generation=generation):
                    pass
            key = (split,case_id,generation)
            if key in self._canonical:
                return deepcopy(self._canonical[key])
        return None

    def lookup(self, case_id, generation=0):
        """Existing validation baseline compatibility, without old-train lookup."""
        return self._find(case_id, generation)

    def load(self, record):
        self._check(record)
        canonical = self._find(record['case_id'], record['generation'], record['split'])
        if canonical is None or _record_digest(record) != _record_digest(canonical):
            raise ValueError('supplied artifact is not canonical for this block/case/generation')
        episode = self.base_catalog.load(deepcopy(canonical))
        if not isinstance(episode, dict):
            raise ValueError('catalog load must return an explicit episode')
        for key in ('case_id', 'split', 'generation', 'block_id'):
            if episode.get(key) != canonical.get(key):
                raise ValueError('loaded episode crossed block/case/split/generation')
        if episode.get('data_role', 'collection') != 'collection':
            raise ValueError('evaluation trace cannot enter block training')
        return episode

    def count(self, split=None, generation=None, status='complete', block_id=None):
        if split is not None and split not in SPLITS:
            raise ValueError('unknown split')
        if generation is not None:
            _generation(generation, self.maximum_generation)
        if status == 'complete':
            return sum(1 for row in self.iter_refs(split, maximum_generation=generation, block_id=block_id)
                       if generation is None or row['generation'] == generation)
        if status not in ('pending', 'running', 'failed'):
            raise ValueError('unknown collection status')
        if block_id is not None and split != 'train':
            raise ValueError('non-complete view count requires train/currentblock')
        if block_id is not None and block_id != self.block_id:
            raise ValueError('cannot count another train block')
        total = 0
        for selected in (SPLITS if split is None else (split,)):
            gens = range(self.maximum_generation+1) if generation is None and selected == 'train' else (0 if generation is None else generation,)
            for gen in gens:
                if selected != 'train' and gen:
                    continue
                total += self.base_catalog.count(split=selected, generation=gen, status=status,
                    block_id=self.block_id if selected == 'train' else None)
        return total

    def data_identity(self, maximum_generation=None, splits=None, *, split=None):
        limit = self._limit(maximum_generation)
        if split is not None:
            if splits is not None:
                raise ValueError('use split or splits, not both')
            splits = (split,)
        splits = ('train',) if splits is None else tuple(splits)
        if not splits or len(set(splits)) != len(splits) or any(s not in SPLITS for s in splits):
            raise ValueError('explicit unique known identity splits required')
        rows = []
        for selected in splits:
            rows.extend((_record_key(row), _record_digest(row)) for row in self.iter_refs(selected, limit))
        h = hashlib.sha256(fingerprint(dict(schema=SCHEMA, mode='current_block_only',
            block_id=self.block_id, maximum_generation=limit, splits=sorted(splits))).encode())
        for key, digest in sorted(rows):
            h.update(fingerprint(dict(key=key, content=digest)).encode())
        return h.hexdigest()

    @property
    def dataset_identity(self):
        return self.data_identity()

    @property
    def collection_identity(self):
        return self.data_identity()


def ensure_block_complete(case_store, catalog, block_id, generation):
    """Check exact current-block IDs and completed metadata, never load arrays.

    The underlying immutable catalog verifies artifact/reference/audit integrity
    while records are resolved. This helper checks the fixed case plan and full
    time/row grid before the Dataset performs its bounded per-case array reads.
    """
    block_id, generation = _block(block_id), _generation(generation)
    if getattr(case_store, 'complete', True) is not True:
        raise ValueError('persisted case plan is incomplete')
    contract = getattr(case_store, 'contract', {})
    duration = contract.get('duration_sec', getattr(case_store, 'duration_sec', None))
    if isinstance(duration, bool) or not isinstance(duration, int) or duration < 50 or duration % 50:
        raise ValueError('case-store contract must specify a positive50-second-grid duration')
    cases = []
    for case in case_store.iter_block(block_id):
        if len(cases)>=2000:raise ValueError('planned block exceeds2000 cases')
        cases.append(case)
    if not cases or len(cases) > 2000:
        raise ValueError('current block must contain1..2000 planned train cases')
    ids = set()
    for case in cases:
        if not isinstance(case, dict) or case.get('split') != 'train' or block_for_case(case) != block_id:
            raise ValueError('case plan crossed the current train block')
        case_id = case.get('id')
        if not isinstance(case_id, str) or not case_id or case_id in ids or case.get('case_id', case_id) != case_id:
            raise ValueError('duplicate/mismatched case IDs in planned block')
        ids.add(case_id)
    view = BlockCatalogView(catalog, block_id, generation)
    seen = set()
    hashes = []
    for row in view.iter_refs('train'):
        key = (row['case_id'], row['generation'])
        if row['case_id'] not in ids or key in seen:
            raise ValueError('completed block has an extra/duplicate case or generation')
        if (row.get('intervals') != duration//50 or row.get('rows') != duration//50+1
                or row.get('dense_rows') != duration+1 or row.get('t_TCG') != duration):
            raise ValueError('completed block row counts or TCG endpoint differ from plan')
        if (not isinstance(row.get('artifact_id'), str) or not row['artifact_id']
                or not isinstance(row.get('sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', row['sha256'])):
            raise ValueError('completed block artifact identity/hash missing')
        seen.add(key); hashes.append((key, _record_digest(row)))
    expected = {(case_id, gen) for case_id in ids for gen in range(generation+1)}
    if seen != expected:
        missing = sorted(expected-seen)
        raise ValueError(f'current block collection incomplete: missing {len(missing)} case/generation records')
    for gen in range(generation+1):
        if catalog.count(split='train', generation=gen, status='complete', block_id=block_id) != len(ids):
            raise ValueError('completed catalog count differs from exact current block IDs')
        for status in ('pending', 'running', 'failed'):
            if catalog.count(split='train', generation=gen, status=status, block_id=block_id):
                raise ValueError('current block contains unfinished/failed collection records')
    return dict(block_id=block_id, case_count=len(ids), generations=list(range(generation+1)),
        episode_count=len(seen), duration_sec=duration,
        case_identity=fingerprint(sorted(cases, key=lambda c:c['id'])),
        dataset_fingerprint=fingerprint(sorted(hashes)),
        scope='exact current-block completed metadata and catalog-resolved artifact identities')
