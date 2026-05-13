import pandas as pd
import numpy as np


def evaluate_results(csv_path: str):
    df = pd.read_csv(csv_path)

    print('\n=== PSNR Results ===')
    for (encoding, controller), method_group in df.groupby(['encoding', 'controller']):
        method = f'{encoding}_{controller}'
        print(f'\n{method}:')
        for std in sorted(method_group['std'].unique()):
            std_group = method_group[method_group['std'] == std]
            print(f'\n  std={std}:')
            for image_name, img_group in std_group.groupby('image'):
                psnrs = img_group['psnr'].values
                print(f'    {image_name}: {np.mean(psnrs):.2f} ± {np.std(psnrs):.2f} dB  (n={len(psnrs)})')
            all_psnrs = std_group['psnr'].values
            print(f'    overall: {np.mean(all_psnrs):.2f} ± {np.std(all_psnrs):.2f} dB  (n={len(all_psnrs)})')

    print('\n=== Summary Table (overall mean PSNR) ===')
    print(f'{"method":<40} {"std":<8} {"mean PSNR":<12} {"std dev":<10} {"n":<5}')
    print('-' * 75)
    for (encoding, controller, std), group in df.groupby(['encoding', 'controller', 'std']):
        method = f'{encoding}_{controller}'
        psnrs = group['psnr'].values
        print(f'{method:<40} {std:<8} {np.mean(psnrs):<12.2f} {np.std(psnrs):<10.2f} {len(psnrs):<5}')


if __name__ == '__main__':
    evaluate_results('assets/checkpoints/results.csv')