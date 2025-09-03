#!/usr/bin/env python3
"""
LRM Teacher Data Splitting Script

Creates train/valid/test splits by episode_id while stratifying by domain.
Groups by episode_id to ensure no episode is split across sets.

Usage:
    python scripts/make_splits.py \
        --inputs data/teacher_traces/*.jsonl \
        --train-out artifacts/splits/train_ids.txt \
        --valid-out artifacts/splits/valid_ids.txt \
        --test-out artifacts/splits/test_ids.txt \
        --seed 1337 --stratify domain
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List
from glob import glob


def load_episode_data(file_paths: List[str]) -> Dict[str, str]:
    """Load episode IDs and their domains from JSONL files."""
    episode_domains = {}

    for file_path in file_paths:
        file_path = Path(file_path)
        if not file_path.exists():
            print(f"Warning: File does not exist: {file_path}")
            continue

        print(f"Loading episodes from: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    record = json.loads(line)
                    episode_id = record.get("episode_id")
                    domain = record.get("domain")

                    if episode_id and domain:
                        if (
                            episode_id in episode_domains
                            and episode_domains[episode_id] != domain
                        ):
                            print(
                                f"Warning: Episode {episode_id} has conflicting domains: "
                                f"{episode_domains[episode_id]} vs {domain}"
                            )
                        episode_domains[episode_id] = domain

                except json.JSONDecodeError as e:
                    print(
                        f"Warning: JSON parse error in {file_path} line {line_num}: {e}"
                    )
                    continue
                except Exception as e:
                    print(f"Warning: Error processing {file_path} line {line_num}: {e}")
                    continue

    return episode_domains


def stratified_split(
    episode_domains: Dict[str, str], seed: int = 1337
) -> tuple[List[str], List[str], List[str]]:
    """
    Create stratified train/valid/test splits (80/10/10) by domain.

    Args:
        episode_domains: Dict mapping episode_id to domain
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_ids, valid_ids, test_ids)
    """
    random.seed(seed)

    # Group episodes by domain
    domain_episodes = defaultdict(list)
    for episode_id, domain in episode_domains.items():
        domain_episodes[domain].append(episode_id)

    train_ids = []
    valid_ids = []
    test_ids = []

    print("Splitting episodes by domain:")
    for domain, episodes in domain_episodes.items():
        print(f"  {domain}: {len(episodes)} episodes")

        # Shuffle episodes within domain
        episodes = list(episodes)
        random.shuffle(episodes)

        n_episodes = len(episodes)
        n_train = int(0.8 * n_episodes)
        n_valid = int(0.1 * n_episodes)
        n_test = n_episodes - n_train - n_valid  # Remaining goes to test

        # Handle edge case where domain has very few episodes
        if n_episodes < 10:
            # For very small domains, put most in train, at least 1 in valid if possible
            if n_episodes >= 3:
                n_train = n_episodes - 2
                n_valid = 1
                n_test = 1
            elif n_episodes == 2:
                n_train = 1
                n_valid = 1
                n_test = 0
            else:  # n_episodes == 1
                n_train = 1
                n_valid = 0
                n_test = 0

        # Split episodes
        train_episodes = episodes[:n_train]
        valid_episodes = episodes[n_train : n_train + n_valid]
        test_episodes = episodes[n_train + n_valid :]

        train_ids.extend(train_episodes)
        valid_ids.extend(valid_episodes)
        test_ids.extend(test_episodes)

        print(
            f"    train: {len(train_episodes)}, valid: {len(valid_episodes)}, test: {len(test_episodes)}"
        )

    return train_ids, valid_ids, test_ids


def save_ids_to_file(ids: List[str], file_path: Path):
    """Save episode IDs to a text file, one per line."""
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as f:
        for episode_id in sorted(ids):  # Sort for consistency
            f.write(f"{episode_id}\n")

    print(f"Saved {len(ids)} episode IDs to: {file_path}")


def validate_splits(train_ids: List[str], valid_ids: List[str], test_ids: List[str]):
    """Validate that splits don't overlap."""
    train_set = set(train_ids)
    valid_set = set(valid_ids)
    test_set = set(test_ids)

    # Check for overlaps
    train_valid_overlap = train_set & valid_set
    train_test_overlap = train_set & test_set
    valid_test_overlap = valid_set & test_set

    if train_valid_overlap:
        raise ValueError(f"Train/valid overlap: {train_valid_overlap}")

    if train_test_overlap:
        raise ValueError(f"Train/test overlap: {train_test_overlap}")

    if valid_test_overlap:
        raise ValueError(f"Valid/test overlap: {valid_test_overlap}")

    print("✅ Split validation passed - no overlapping episode IDs")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Split teacher data by episode ID with stratification"
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Input JSONL files (supports glob patterns)",
    )
    parser.add_argument(
        "--train-out", required=True, help="Output file for train episode IDs"
    )
    parser.add_argument(
        "--valid-out", required=True, help="Output file for validation episode IDs"
    )
    parser.add_argument(
        "--test-out", required=True, help="Output file for test episode IDs"
    )
    parser.add_argument(
        "--seed", type=int, default=1337, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--stratify",
        choices=["domain"],
        default="domain",
        help="Stratification method (currently only domain supported)",
    )

    args = parser.parse_args()

    print("Starting data splitting")
    print(f"Input patterns: {args.inputs}")
    print(f"Seed: {args.seed}")
    print(f"Stratify by: {args.stratify}")

    # Expand glob patterns to get all files
    all_files = []
    for pattern in args.inputs:
        matched_files = glob(pattern)
        if not matched_files:
            print(f"Warning: No files found matching pattern: {pattern}")
        all_files.extend(matched_files)

    if not all_files:
        print("Error: No input files found")
        return 1

    print(f"Found {len(all_files)} input files")

    # Load episode data
    episode_domains = load_episode_data(all_files)

    if not episode_domains:
        print("Error: No episodes found in input files")
        return 1

    print(f"Found {len(episode_domains)} unique episodes")

    # Domain distribution
    domain_counts = defaultdict(int)
    for domain in episode_domains.values():
        domain_counts[domain] += 1

    print("Domain distribution:")
    for domain, count in sorted(domain_counts.items()):
        print(f"  {domain}: {count} episodes")

    # Create splits
    train_ids, valid_ids, test_ids = stratified_split(episode_domains, args.seed)

    # Validate splits
    validate_splits(train_ids, valid_ids, test_ids)

    # Save splits
    save_ids_to_file(train_ids, Path(args.train_out))
    save_ids_to_file(valid_ids, Path(args.valid_out))
    save_ids_to_file(test_ids, Path(args.test_out))

    # Summary
    total_episodes = len(train_ids) + len(valid_ids) + len(test_ids)
    print("\nSplit summary:")
    print(
        f"  Train: {len(train_ids)} episodes ({len(train_ids) / total_episodes * 100:.1f}%)"
    )
    print(
        f"  Valid: {len(valid_ids)} episodes ({len(valid_ids) / total_episodes * 100:.1f}%)"
    )
    print(
        f"  Test:  {len(test_ids)} episodes ({len(test_ids) / total_episodes * 100:.1f}%)"
    )
    print(f"  Total: {total_episodes} episodes")

    print("\n✅ Data splitting completed successfully")
    return 0


if __name__ == "__main__":
    exit(main())
