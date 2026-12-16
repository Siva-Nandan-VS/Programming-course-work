from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent
CATEGORICAL_FEATURES = ['protocol_type', 'service', 'flag']
TARGET_COLUMNS = ['label', 'attack_type']


def dataset_summary(name, frame):
    lines = [
        f'{name}:',
        f'  Rows: {len(frame):,}',
        f'  Columns: {len(frame.columns):,}',
        f'  Duplicate rows: {int(frame.duplicated().sum()):,}',
        f'  Missing values: {int(frame.isna().sum().sum()):,}',
    ]
    if 'label' in frame:
        labels = frame['label'].value_counts(dropna=False).sort_index()
        lines.append('  Label distribution:')
        for label, count in labels.items():
            name_for_label = {0: 'normal', 1: 'attack'}.get(label, str(label))
            lines.append(f'    {name_for_label}: {count:,} ({count / len(frame) * 100:.2f}%)')
    return lines


def main():
    train = pd.read_csv(BASE_DIR / 'Train.csv')
    test = pd.read_csv(BASE_DIR / 'Test.csv')
    report = [
        'Initial Exploration and Analysis of the Dataset',
        '=' * 51,
        '',
        *dataset_summary('Training data (Train.csv)', train),
        '',
        *dataset_summary('Test data (Test.csv)', test),
        '',
        'Categorical feature cardinality in training data:',
    ]
    for column in CATEGORICAL_FEATURES:
        if column in train:
            report.append(f'  {column}: {train[column].nunique(dropna=False)} unique values')

    if 'attack_type' in train:
        report.extend(['', 'Training attack type counts (including normal):'])
        counts = train['attack_type'].value_counts(dropna=False)
        report.extend(f'  {kind}: {count:,}' for kind, count in counts.items())

    numeric_columns = [
        column for column in train.select_dtypes(include='number').columns
        if column not in CATEGORICAL_FEATURES + ['attack_type']
    ]
    correlation = train[numeric_columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(18, 15))
    sns.heatmap(
        correlation, cmap='vlag', center=0, vmin=-1, vmax=1, square=True,
        linewidths=0.15, cbar_kws={'label': 'Pearson correlation'}, ax=ax
    )
    ax.set_title('Training Dataset: Numeric Feature Correlations', fontsize=16, pad=16)
    ax.tick_params(axis='x', labelrotation=90, labelsize=8)
    ax.tick_params(axis='y', labelrotation=0, labelsize=8)
    fig.text(
        0.5, 0.01,
        'Train.csv · Numeric columns only; protocol_type, service, flag, and attack_type excluded.',
        ha='center', fontsize=9
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUTPUT_DIR / 'dataset_correlation_heatmap.png', dpi=220, bbox_inches='tight')
    plt.close(fig)

    report.extend([
        '',
        'Correlation heatmap:',
        '  Pearson correlations are calculated for numeric columns in Train.csv.',
        '  Categorical code columns and attack_type are excluded because numeric codes do not imply order.',
        '  label is included as a binary target for exploratory comparison; correlation does not imply causation.',
    ])
    (OUTPUT_DIR / 'dataset_analysis.txt').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(f'Analysis saved to {OUTPUT_DIR / "dataset_analysis.txt"}')
    print(f'Heatmap saved to {OUTPUT_DIR / "dataset_correlation_heatmap.png"}')


if __name__ == '__main__':
    main()
