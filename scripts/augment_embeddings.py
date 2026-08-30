#!/usr/bin/env python
"""Generate augmented SMILES variants for re-embedding.

For each SMILES in an embedding CSV, generates N randomised SMILES and
writes them to an output CSV for subsequent re-embedding with the same
pre-trained model.

Usage::

    python scripts/augment_embeddings.py \
        --embedding data/embeddings/chemberta.csv \
        --n-aug 5 \
        --output data/embeddings/chemberta_augmented_smiles.csv

Note: Morgan fingerprints produce identical vectors for all SMILES
representations of the same molecule, so augmentation only benefits
learned embeddings (ChemBERTa, 3DInfomax, UniMol).
"""

from __future__ import annotations

import argparse
import csv
import os

from polymertl.data.augmentation import SMILESAugmentor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate augmented SMILES for re-embedding"
    )
    parser.add_argument(
        "--embedding", type=str, required=True, help="Path to embedding CSV"
    )
    parser.add_argument(
        "--n-aug", type=int, default=5, help="Number of augmentations per molecule"
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Output CSV path (default: auto)"
    )
    args = parser.parse_args()

    # Read SMILES from embedding CSV (first column is typically SMILES)
    smiles_list = []
    with open(args.embedding) as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            if row:
                smiles_list.append(row[0])

    augmentor = SMILESAugmentor(n_augmentations=args.n_aug)

    # Generate augmented SMILES
    output_path = args.output
    if output_path is None:
        base, ext = os.path.splitext(args.embedding)
        output_path = f"{base}_augmented_smiles{ext}"

    total_variants = 0
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["original_smiles", "augmented_smiles", "variant_index"])
        for smi in smiles_list:
            variants = augmentor.enumerate_smiles(smi)
            for vi, variant in enumerate(variants):
                writer.writerow([smi, variant, vi])
                total_variants += 1

    print(f"Generated {total_variants} SMILES variants from {len(smiles_list)} molecules")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
