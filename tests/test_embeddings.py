import numpy as np
import pyarrow as pa
import pytest

from deezer_apc.data.embeddings import dequantise, from_arrow, from_codes, l2_normalise, scatter
from tests.synthetic import quantise


def test_dequantise_handover_example() -> None:
    out = dequantise(np.array([[64, -127, 0]], np.int8), np.array([0.02], np.float32))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[0], [1.28, -2.54, 0.0], rtol=1e-6)


def test_zero_vector_has_scale_zero_and_is_missing() -> None:
    emb = from_codes(np.zeros((1, 4), np.int8), np.array([True]), np.array([0.0], np.float32))
    assert not emb.has[0]
    assert not emb.vectors().any()
    assert emb.scale[0] == 0


def test_quantise_dequantise_roundtrip_preserves_direction() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 32)).astype(np.float32)
    codes, scale = quantise(x)
    rebuilt = dequantise(codes, scale)
    np.testing.assert_allclose(rebuilt, x, atol=scale.max() / 2 + 1e-6)  # rounding error <= scale / 2
    cos = (l2_normalise(rebuilt)[0] * l2_normalise(x)[0]).sum(1)
    assert cos.min() > 0.999


def test_vectors_are_unit_norm_and_scale_is_kept() -> None:
    emb = from_codes(np.array([[3, 4], [0, 0]], np.int8), np.array([True, True]), np.array([0.5, 0.0]))
    np.testing.assert_allclose(np.linalg.norm(emb.vectors(), axis=1), [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(emb.vectors(np.array([0])), [[0.6, 0.8]], atol=1e-6)
    assert emb.codes.dtype == np.int8  # stored compactly
    assert emb.scale.tolist() == [0.5, 0.0]
    assert emb.has.tolist() == [True, False]


def test_from_arrow_handles_nulls_and_bad_lengths() -> None:
    lists = pa.array([[127, 0], None, [0, -127], [1, 2, 3], []], type=pa.list_(pa.int8()))
    scales = pa.array([0.1, None, 0.2, 0.3, 0.0], type=pa.float32())
    emb = from_arrow(lists, scales)
    assert emb.dim == 2
    assert emb.has.tolist() == [True, False, True, False, False]
    np.testing.assert_allclose(emb.vectors()[0], [1.0, 0.0])
    np.testing.assert_allclose(emb.vectors()[2], [0.0, -1.0])
    assert emb.scale[1] == 0 and emb.scale[3] == 0
    assert emb.scale[0] == pytest.approx(0.1)


def test_from_arrow_on_sliced_chunked_input() -> None:
    full = pa.array([[1, 1], [2, 0], [0, 3]], type=pa.list_(pa.int8()))
    chunked = pa.chunked_array([full.slice(1, 1), full.slice(2, 1)])
    emb = from_arrow(chunked, pa.chunked_array([pa.array([1.0, 1.0], pa.float32())]))
    np.testing.assert_allclose(emb.vectors(), [[1.0, 0.0], [0.0, 1.0]])


def test_scatter_places_rows() -> None:
    emb = from_codes(np.array([[1, 0]], np.int8), np.array([True]), np.array([1.0]))
    full = scatter(emb, np.array([2]), 4)
    assert full.has.tolist() == [False, False, True, False]
    assert full.vectors().shape == (4, 2)


def test_normalised_vectors_match_dequantised_direction() -> None:
    rng = np.random.default_rng(3)
    codes, scale = quantise(rng.normal(size=(20, 8)).astype(np.float32))
    emb = from_codes(codes.copy(), np.ones(20, bool), scale)
    expected = l2_normalise(dequantise(codes, scale))[0]
    np.testing.assert_allclose(emb.vectors(), expected, atol=1e-6)


def test_non_contiguous_lists_use_the_gather_path() -> None:
    lists = pa.array([[1, 0], [9, 9, 9], [0, 2]], type=pa.list_(pa.int8()))  # middle row breaks contiguity
    emb = from_arrow(lists, pa.array([1.0, 1.0, 1.0], pa.float32()))
    assert emb.has.tolist() == [True, False, True]
    np.testing.assert_allclose(emb.vectors(), [[1, 0], [0, 0], [0, 1]])


def test_centred_projection_keeps_more_int8_levels() -> None:
    from deezer_apc.data.embeddings import fit_projection, from_codes, project, quantise

    rng = np.random.default_rng(0)
    shared = rng.normal(size=32)
    raw = 4 * shared / np.linalg.norm(shared) + rng.normal(size=(400, 32)) / np.sqrt(32)
    codes, scale = quantise(raw.astype(np.float32))
    emb = from_codes(codes, np.ones(400, bool), scale)
    unit = emb.vectors()
    mean = unit.mean(axis=0)
    plain = project(emb, fit_projection(unit, 8))
    centred = project(emb, fit_projection(unit - mean, 8), mean)
    assert np.array_equal(centred.scale, emb.scale)  # original scale kept

    def levels(e):
        c = e.codes.astype(np.float32)
        return float(np.median(np.abs(c - c.mean(axis=0)).max(axis=1)))

    assert levels(centred) > 3 * levels(plain)
