"""src/grouping.py testleri (torch gerekmez). Çalıştır: python -m pytest -q tests/test_grouping.py"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from grouping import compute_groups, grouped_train_val_indices, load_or_make_groups  # noqa: E402

N_SLIDES, PER_SLIDE = 10, 60


def fake_slides(seed=0):
    """Her 'slayt' kendine özgü bir taban renge sahip; yamalar bu renk etrafında gürültülü."""
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 215, size=(N_SLIDES, 3))
    slide_of = np.repeat(np.arange(N_SLIDES), PER_SLIDE)
    noise = rng.normal(0, 8, size=(len(slide_of), 32, 32, 3))
    images = np.clip(base[slide_of][:, None, None, :] + noise, 0, 255).astype(np.uint8)
    labels = rng.choice(4, size=len(slide_of), p=[0.06, 0.24, 0.44, 0.26])
    return images, slide_of, labels


def test_clusters_recover_slides():
    images, slide_of, _ = fake_slides()
    g = compute_groups(images, n_clusters=N_SLIDES, seed=1)
    # her slaydın yamaları (neredeyse) tek kümede olmalı
    for s in range(N_SLIDES):
        counts = np.bincount(g[slide_of == s])
        assert counts.max() / PER_SLIDE > 0.9


def test_grouped_split_is_disjoint_and_complete():
    images, _, labels = fake_slides()
    g = compute_groups(images, n_clusters=N_SLIDES, seed=1)
    tr, va = grouped_train_val_indices(labels, g, val_fraction=0.15, seed=42)
    assert set(tr).isdisjoint(va)
    assert sorted(tr + va) == list(range(len(labels)))
    assert set(g[tr]).isdisjoint(set(g[va]))          # hiçbir grup iki tarafta birden yok
    assert 0.05 < len(va) / len(labels) < 0.30


def test_grouped_split_deterministic():
    images, _, labels = fake_slides()
    g = compute_groups(images, n_clusters=N_SLIDES, seed=1)
    a = grouped_train_val_indices(labels, g, 0.15, 42)
    b = grouped_train_val_indices(labels, g, 0.15, 42)
    assert a == b


def test_load_or_make_groups_maps_by_name_and_caches(tmp_path):
    images, _, labels = fake_slides()
    names = np.array([f"{i:05d}_train_{['0','1+','2+','3+'][l]}.png" for i, l in enumerate(labels)])
    np.savez(tmp_path / "HE_train_32.npz", images=images, labels=labels, names=names)
    # IHC önbelleği farklı sırada olsa da gruplar dosya adıyla eşlenmeli
    order = np.random.default_rng(3).permutation(len(names))
    g1 = load_or_make_groups(str(tmp_path), 32, [str(n) for n in names[order]], "HE", N_SLIDES, 1)
    assert (tmp_path / "groups_HE_32_k10_s1.npz").exists()
    g2 = load_or_make_groups(str(tmp_path), 32, [str(n) for n in names], "HE", N_SLIDES, 1)  # önbellekten
    assert np.array_equal(g1, g2[order])


def test_missing_name_raises(tmp_path):
    images, _, labels = fake_slides()
    names = np.array([f"{i:05d}_train_0.png" for i in range(len(labels))])
    np.savez(tmp_path / "HE_train_32.npz", images=images, labels=labels, names=names)
    with pytest.raises(ValueError):
        load_or_make_groups(str(tmp_path), 32, ["yok_train_0.png"], "HE", N_SLIDES, 1)
