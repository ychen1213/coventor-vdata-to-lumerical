"""Store selected native occupation planes for continuous XY sections.

An anchor is a plane of 8-bit cumulative material counts (0 through 128).
Run-length encoding is spatial only. Linear interpolation along Z happens on
those counts, before extracting the contour. Mergers, holes and finite ends
therefore need no cross-plane polygon correspondence. The default stores every
native plane and count losslessly. Optional Z thinning and count quantization
are separate lossy settings. Coordinates and lengths are in µm.
"""

from functools import lru_cache
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from weakref import WeakKeyDictionary

import numpy as np
from shapely.geometry import Polygon, box

import rcwa_backend  # Registers the project's independent XY contour reader.
from sections import mask

_anchor_cache = WeakKeyDictionary()


def _runs(plane, transpose):
    """Count lengths in the chosen scanning direction, including whole rows."""
    values = (plane.T if transpose else plane).ravel()
    boundaries = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, values.size]
    return np.diff(boundaries).astype(np.uint32), values[boundaries[:-1]]


def _sparse_plane(plane):
    """Sorted run starts in one common XY order, for cross-Z comparisons."""
    flat = plane.ravel()
    starts = np.r_[0, np.flatnonzero(flat[1:] != flat[:-1]) + 1]
    return starts, flat[starts].astype(np.int64)


def _interpolation_error(left, middle, right, before, after):
    """Exact max error multiplied by the anchor interval, evaluated once per run."""
    starts = np.union1d(np.union1d(left[0], right[0]), middle[0])
    def at(plane):
        return plane[1][np.searchsorted(plane[0], starts, side="right") - 1]
    return int(np.max(np.abs((before + after) * at(middle) - after * at(left) - before * at(right))))


def adaptive_anchors(field, max_error_counts):
    """Split at the worst native-Z reconstruction error until every cell passes.

    Test all occupied cumulative channels together. Reusing the same anchors for
    nested material occupations preserves their ordering during interpolation.
    The bound is on native occupation counts, not on a boundary displacement.
    """
    if (not isinstance(max_error_counts, (int, np.integer))
            or not 0 <= max_error_counts <= 128):
        raise ValueError("max_error_counts must be an integer from 0 to 128")
    tolerance = int(max_error_counts)
    cache = _anchor_cache.setdefault(field, {})
    if tolerance in cache:
        return cache[tolerance]
    roles = field.meta.get("roles")
    channels = [0, 1, 2] if roles is None else [0] + [
        i for i, name in ((1, "oxide"), (2, "nitride")) if name in roles
    ]
    nz = int(field.shape[2])
    planes = []
    for k in range(nz):
        plane = field.ds[k]
        planes.append([_sparse_plane(plane[..., c]) for c in channels])
    anchors = {0, nz - 1}
    pending = [(0, nz - 1)]
    while pending:
        lo, hi = pending.pop()
        span = hi - lo
        worst = tolerance * span
        split = None
        for mid in range(lo + 1, hi):
            error = max(_interpolation_error(a, b, c, mid - lo, hi - mid)
                        for a, b, c in zip(planes[lo], planes[mid], planes[hi]))
            if error > worst or (error == worst and split is not None
                                 and abs(2 * mid - lo - hi) < abs(2 * split - lo - hi)):
                split, worst = mid, error
        if split is not None:
            anchors.add(split)
            pending.extend(((lo, split), (split, hi)))
    chosen = np.array(sorted(anchors), dtype=np.int64)
    chosen.flags.writeable = False
    cache[tolerance] = chosen
    return chosen


class EdgeProfiles:
    """One native cumulative material channel, decoupled from the source file."""

    def __init__(self, metadata, anchor_indices, mapping, transposed, offsets, lengths, counts):
        if metadata.get("format") != "occupancy-runs-v1":
            raise ValueError("Unknown horizontal profile format")
        self.origin = np.asarray(metadata["origin_um"], dtype=float)
        self.shape = np.asarray(metadata["shape_xyz"], dtype=np.int64)
        self.pitch = float(metadata["pitch_um"])
        self.source_sha256 = metadata["source_sha256"]
        self.channel = int(metadata["channel"])
        self.z_stride = int(metadata["z_stride"])
        self.max_error_counts = metadata.get("max_error_counts")
        self.count_step = int(metadata.get("count_step", 1))
        self.anchor_indices = np.asarray(anchor_indices)
        self.mapping = np.asarray(mapping)
        self.transposed = np.asarray(transposed)
        self.offsets = np.asarray(offsets)
        self.lengths = np.asarray(lengths)
        self.counts = np.asarray(counts)
        self._validate()
        self.upper = self.origin + self.shape * self.pitch
        self.bounds = np.array([self.origin[0], self.upper[0], self.origin[1], self.upper[1]])
        self.cell = box(*self.bounds[[0, 2, 1, 3]])
        self.x, self.y = [
            np.r_[o, o + (np.arange(n) + .5) * self.pitch, u]
            for o, n, u in zip(self.origin[:2], self.shape[:2], self.upper[:2])
        ]
        self._decode = lru_cache(maxsize=3)(self._decode_uncached)

    def _validate(self):
        if (self.shape.shape != (3,) or np.any(self.shape <= 0) or self.origin.shape != (3,)
                or not np.isfinite(self.origin).all() or not np.isfinite(self.pitch) or self.pitch <= 0
                or self.channel not in (0, 1, 2) or self.z_stride < 1
                or self.count_step not in (1, 2, 4, 8, 16, 32, 64)):
            raise ValueError("Invalid native profile grid or channel")
        if (self.anchor_indices.ndim != 1 or self.anchor_indices.size < 1
                or self.anchor_indices.dtype.kind != "i" or self.anchor_indices[0] != 0
                or self.anchor_indices[-1] != self.shape[2] - 1 or np.any(np.diff(self.anchor_indices) <= 0)
                or self.mapping.shape != self.anchor_indices.shape or self.mapping.dtype.kind != "i"
                or self.transposed.ndim != 1 or self.transposed.dtype != np.bool_
                or np.any(self.mapping < 0) or np.any(self.mapping >= self.transposed.size)):
            raise ValueError("Invalid native profile anchor sequence")
        if (self.offsets.shape != (self.transposed.size + 1,) or self.offsets.dtype.kind != "i"
                or self.offsets[0] != 0 or np.any(np.diff(self.offsets) <= 0)
                or self.offsets[-1] != self.lengths.size or self.lengths.ndim != 1
                or self.counts.shape != self.lengths.shape or self.lengths.dtype != np.uint32
                or self.counts.dtype != np.uint8 or np.any(self.lengths == 0) or np.any(self.counts > 128)):
            raise ValueError("Invalid native profile run arrays")
        totals = np.add.reduceat(self.lengths, self.offsets[:-1], dtype=np.uint64)
        if np.any(totals != int(self.shape[0]) * int(self.shape[1])):
            raise ValueError("The encoded runs do not fill a complete XY plane")

    @classmethod
    def fit(cls, field, channel=0, z_stride=1, max_error_counts=None, count_step=1):
        """Choose one of three controls beyond full native replay.

        z_stride sets a fixed interval. max_error_counts controls the adaptive
        Z interpolant's maximum deviation at native cell centres. count_step
        rounds occupancy on the full Z grid with a maximum error of half a step.
        All three operation modes use native counts on the 0..128 scale.
        """
        if not isinstance(z_stride, (int, np.integer)) or z_stride < 1:
            raise ValueError("z_stride must be a positive integer")
        if not isinstance(channel, (int, np.integer)) or channel not in (0, 1, 2):
            raise ValueError("Expected cumulative material channel 0, 1 or 2")
        if not isinstance(count_step, (int, np.integer)) or count_step not in (1, 2, 4, 8, 16, 32, 64):
            raise ValueError("count_step must be a power of two between 1 and 64")
        if count_step > 1 and (max_error_counts is not None or z_stride != 1):
            raise ValueError("Fractional-count quantization requires every native Z plane")
        raw = np.arange(129)
        quantized = np.rint(raw / count_step) * count_step
        # Preserve the sign relative to the strict 64/128 contour, including
        # cells exactly on the plateau. One monotone table serves all materials.
        quantized[:64] = np.minimum(quantized[:64], 63)
        quantized[65:] = np.maximum(quantized[65:], 65)
        lookup = quantized.astype(np.uint8)
        nx, ny, nz = map(int, field.shape)
        if nx * ny > np.iinfo(np.uint32).max:
            raise ValueError("A single run can hold at most 2^32 - 1 XY cells")
        if max_error_counts is None:
            anchors = np.unique(np.r_[np.arange(0, nz, z_stride, dtype=np.int64), nz - 1])
        else:
            if z_stride != 1:
                raise ValueError("Choose either a uniform z_stride or an adaptive max_error_counts")
            anchors = adaptive_anchors(field, max_error_counts)
        mapping, directions, lengths, counts = [], [], [], []
        for k in anchors:
            plane = field.ds[int(k), :, :, int(channel)]
            if count_step > 1:
                plane = lookup[plane]
            # Vertical walls, horizontal caps and a large uniform substrate can
            # favour opposite runs. Compare counts without building both tables.
            nx_changes = (np.count_nonzero(plane[:, 1:] != plane[:, :-1])
                          + np.count_nonzero(plane[1:, 0] != plane[:-1, -1]))
            ny_changes = (np.count_nonzero(plane[1:, :] != plane[:-1, :])
                          + np.count_nonzero(plane[0, 1:] != plane[-1, :-1]))
            transpose = bool(ny_changes < nx_changes)
            size, value = _runs(plane, transpose)
            if (not counts or transpose != directions[-1] or not np.array_equal(size, lengths[-1])
                    or not np.array_equal(value, counts[-1])):
                directions.append(transpose)
                lengths.append(size)
                counts.append(value)
            mapping.append(len(counts) - 1)
        meta = dict(format="occupancy-runs-v1", origin_um=field.origin.tolist(),
                    shape_xyz=[nx, ny, nz], pitch_um=float(field.pitch),
                    source_sha256=field.meta["source_sha256"], channel=int(channel), z_stride=int(z_stride),
                    max_error_counts=None if max_error_counts is None else int(max_error_counts),
                    count_step=int(count_step))
        offsets = np.r_[0, np.cumsum([v.size for v in counts], dtype=np.int64)]
        return cls(meta, anchors, np.asarray(mapping, dtype=np.int64), np.array(directions),
                   offsets, np.concatenate(lengths), np.concatenate(counts))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(format="occupancy-runs-v1", origin_um=self.origin.tolist(),
                    shape_xyz=self.shape.tolist(), pitch_um=self.pitch,
                    source_sha256=self.source_sha256, channel=self.channel, z_stride=self.z_stride,
                    max_error_counts=self.max_error_counts, count_step=self.count_step)
        with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as tmp:
            temporary = Path(tmp.name)
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, metadata=json.dumps(meta), anchor_indices=self.anchor_indices,
                                    mapping=self.mapping, transposed=self.transposed, offsets=self.offsets,
                                    lengths=self.lengths, counts=self.counts)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            return cls(json.loads(archive["metadata"].item()), *[
                archive[key] for key in ("anchor_indices", "mapping", "transposed", "offsets", "lengths", "counts")
            ])

    def _decode_uncached(self, key):
        lo, hi = self.offsets[key:key + 2]
        nx, ny = self.shape[:2]
        flat = np.repeat(self.counts[lo:hi], self.lengths[lo:hi])
        plane = flat.reshape(nx, ny).T if self.transposed[key] else flat.reshape(ny, nx)
        return plane

    def sample(self, z_um):
        """Return a Y,X plane of cumulative counts, matching the native Z rule."""
        if not np.isfinite(z_um):
            raise ValueError("Section height must be finite")
        if z_um < self.origin[2] or z_um > self.upper[2]:
            return np.zeros(tuple(self.shape[1::-1]), dtype=np.float32)
        native_k = float(np.clip((z_um - self.origin[2]) / self.pitch - .5, 0, self.shape[2] - 1))
        a = np.searchsorted(self.anchor_indices, native_k, side="right") - 1
        first = self._decode(int(self.mapping[a])).astype(np.float32)
        if a == self.anchor_indices.size - 1 or native_k == self.anchor_indices[a]:
            return first
        b = a + 1
        t = float((native_k - self.anchor_indices[a]) / (self.anchor_indices[b] - self.anchor_indices[a]))
        second = self._decode(int(self.mapping[b])).astype(np.float32)
        # Preserve the native float32 rule even when both anchors are equal,
        # including the exact 64/128 threshold on broad plateaus.
        return (1 - t) * first + t * second

    def section(self, z_um):
        """Return the native 0.5 contour, preserving holes and disconnected parts."""
        if not np.isfinite(z_um):
            raise ValueError("Section height must be finite")
        if z_um < self.origin[2] or z_um > self.upper[2]:
            return Polygon()
        return mask(self.sample(z_um), 64, self.x, self.y, self.cell)
