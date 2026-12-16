from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent


def main():
    train = pd.read_csv(BASE_DIR / 'Train.csv')
    test = pd.read_csv(BASE_DIR / 'Test.csv')

    lines = [
        'Initial Exploration and Analysis of the Dataset',
        '=' * 51,
        '',
        'Dataset dimensions:',
        f'  Train.csv: {len(train):,} rows, {len(train.columns):,} columns',
        f'  Test.csv:  {len(test):,} rows, {len(test.columns):,} columns',
        '',
        'Training class proportions:',
    ]
    for label, count in train['label'].value_counts().sort_index().items():
        class_name = 'normal' if int(label) == 0 else 'attack'
        lines.append(f'  {class_name}: {count:,} ({count / len(train) * 100:.2f}%)')

    lines.extend(['', 'Training dataset descriptive statistics:',
                  train.describe(include='all').to_string()])
    report_path = OUTPUT_DIR / 'dataset_analysis.txt'
    report_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Analysis saved to {report_path}')


if __name__ == '__main__':
    main()
