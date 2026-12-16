#!/usr/bin/env python3
"""Size comparisons on matched real/synthetic samples; never invent utility labels."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, sha256_file
from build_train_multicamera_e4_dataset import jsonl, read_json, csv_bytes, stats, VARIANTS, CAMERAS


def summarize(dataset, output):
    dataset = dataset.resolve(strict=True)
    if (dataset / '.incomplete').exists():
        raise ValueError('Dataset is incomplete')
    if output.exists():
        raise FileExistsError(output)
    rows = jsonl(dataset / 'samples.jsonl')
    assets = {r['asset_id']: r for r in jsonl(dataset / 'assets.jsonl')}
    original = {r['sample_id']: r for r in rows if r['variant'] == 'ORIGINAL'}
    pairs = []
    for row in rows:
        if row['variant'] == 'ORIGINAL':
            continue
        control = original[row['sample_id']]
        for camera in CAMERAS:
            real = assets[control['view_asset_ids'][camera]]
            altered = assets[row['view_asset_ids'][camera]]
            if real['wire'] is None or altered['wire'] is None:
                raise ValueError('Cannot compare a missing matched camera')
            pairs.append({'event_id': row['event_id'], 'sample_id': row['sample_id'], 'sequence': row['sequence'],
                'split': row['split'], 'variant': row['variant'], 'camera': camera,
                'was_synthetically_changed': camera in VARIANTS[row['variant']],
                'original_bytes': real['wire']['bytes'], 'variant_bytes': altered['wire']['bytes'],
                'delta_bytes': altered['wire']['bytes'] - real['wire']['bytes'],
                'original_asset_id': real['asset_id'], 'variant_asset_id': altered['asset_id'],
                'visibility_change': None, 'utility_gain': None})
    summary = []
    for variant in list(VARIANTS)[1:]:
        for camera in CAMERAS:
            selected = [r for r in pairs if r['variant'] == variant and r['camera'] == camera]
            summary.append({'variant': variant, 'camera': camera, 'paired_sample_count': len(selected),
                'original_median_bytes': stats([r['original_bytes'] for r in selected])['median'],
                'variant_median_bytes': stats([r['variant_bytes'] for r in selected])['median'],
                'paired_median_delta_bytes': stats([r['delta_bytes'] for r in selected])['median'],
                'interpretation': 'COMPRESSION_COST_ONLY_NOT_READABILITY_OR_UTILITY'})
    output.mkdir(parents=True, exist_ok=False)
    exclusive_write_bytes(output / 'paired_stress_comparison.csv', csv_bytes(pairs))
    exclusive_write_bytes(output / 'paired_size_summary.csv', csv_bytes(summary))
    exclusive_write_json(output / 'analysis_manifest.json', {
        'schema': 'e4_multicamera_matched_size_analysis.v1',
        'dataset_manifest_sha256': sha256_file(dataset / 'dataset_manifest.json'),
        'samples_sha256': sha256_file(dataset / 'samples.jsonl'),
        'assets_sha256': sha256_file(dataset / 'assets.jsonl'),
        'events_by_sequence': dict(Counter(e['sequence'] for e in jsonl(dataset / 'events.jsonl'))),
        'matched_samples': len({r['sample_id'] for r in pairs}), 'camera_pair_comparisons': len(pairs),
        'all_sample_size_summary': '../metrics_by_condition.csv',
        'formal_accuracy': None, 'measured_evidence_utility': None,
        'claim_boundary': ['Real 100-sample size range and synthetic 16-sample size range have different populations.',
            'Paired CSV compares exactly the same source timestamps/cameras.',
            'Smaller frost JPEGs do not establish better readability or higher utility.',
            'Original sequences are train-only development data, not a held-out evaluation.']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summarize(args.dataset, args.output.resolve())
