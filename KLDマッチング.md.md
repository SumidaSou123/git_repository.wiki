# **📉 KLD-based Descriptor Filtering マニュアル**

このスクリプトは、SIFT記述子間の類似度を\*\*カルバック・ライブラー情報量（Kullback-Leibler Divergence, KLD）\*\*を用いて評価し、冗長性の高い特徴点（非常に似た記述子を持つ特徴点）を除去することで、特徴点マッチングの効率化と精度向上を図るためのツールです。

## **🚀 実行方法**

Pythonスクリプトを実行する際は、以下のコマンドライン引数を指定できます。

### **📌 コマンド例**

デフォルト設定で実行する場合:

python your\_script\_name.py

特定の閾値（KLD=0.8）とクラスタリング法を指定して実行する場合:

python your\_script\_name.py \--threshold 0.8 \--method clustering

### **⚙️ コマンドライン引数**

| 引数名 | 型 | デフォルト値 | 説明 |
| :---- | :---- | :---- | :---- |
| \--threshold | float | 0.5 | **記述子間KLD閾値**。この値未満のKLDを持つ記述子は類似していると判断され、除去対象となります。値を大きくすると除去される特徴点が増えます。 |
| \--method | str | greedy | **除去方法**。greedy (貪欲法) または clustering (クラスタリング) を選択します。 |
| \--min-features | int | 50 | フレームごとに**最低限保持する特徴点の数**。この数を下回る場合はフィルタリングを行いません。 |
| \--max-compare | int | 10000 | (--method clustering のみ) 計算量削減のため、比較対象とする**Response値上位の特徴点数**。 |
| \--input | str | ./hdf5/panorama\_sift\_frames.h5 | **入力HDF5ファイル**のパス。SIFT特徴点データを含む必要があります。 |
| \--output | str | ./hdf5/panorama\_sift\_frames\_kld\_descriptor.h5 | **出力HDF5ファイル**のパス。フィルタリング後の特徴点データが保存されます。 |

## **💡 原理**

本フィルタリングは、SIFT記述子（128次元）を**確率分布**として扱い、その情報量の違い（類似度）をKLDで測定します。

1. **記述子の確率分布への正規化 (descriptor\_to\_probability):**  
   * SIFT記述子の各次元の値を正規化し、合計が1となるように変換することで、128次元の**確率分布** $P$ と見なします。  
   * ゼロ除算対策として微小値 ($10^{-10}$) を加算しています。  
2. **KLD（カルバック・ライブラー情報量）の計算 (compute\_descriptor\_kld):**  
   * 2つの記述子 $P\_A$ と $P\_B$ の間のKLDは、$\\text{KLD}(P\_A \\| P\_B) \= \\sum\_{i} P\_A(i) \\log \\left( \\frac{P\_A(i)}{P\_B(i)} \\right)$ で計算されます。  
   * この値が**小さい**ほど、2つの記述子は**類似**している（情報量の差が小さい/冗長性が高い）と判断されます。  
3. **フィルタリング:**  
   * KLDが閾値未満の記述子のペアを「冗長なペア」と見なし、一方を除去します。

### **🪓 除去アルゴリズムの詳細**

#### **A. 貪欲法 (filter\_descriptors\_greedy)**

Response値（特徴点の信頼度）が**高い順**に特徴点を処理します。

1. Response値で特徴点を降順ソートします。  
2. Responseが最大の特徴点を保持リストに追加します。  
3. 残りの特徴点について、**保持リスト内の**全ての特徴点とのKLDを計算します。  
4. **全ての**保持点とのKLDが閾値より大きい場合（=どの保持点とも似ていない場合）にのみ、その特徴点を保持リストに追加します。  
5. これにより、信頼度の高い**非冗長な**特徴点から優先的に保持されます。

#### **B. クラスタリング法 (filter\_descriptors\_clustering)**

計算量の多いKLDを事前に計算し、類似度に基づいてクラスタを作成します。

1. **全ペアのKLD距離行列**を計算します。KLDは非対称なため、$(KLD(P\_A \\| P\_B) \+ KLD(P\_B \\| P\_A)) / 2$ を用いて対称化します。  
   * *注:* 大量の特徴点の場合、計算量削減のためResponse上位 max\_compare 個に限定されます。  
2. KLDが閾値未満の記述子同士を**類似ペア**としてクラスタにグルーピングします。  
3. 各クラスタ内から、最もResponse値が高い特徴点を**代表点**として選択し、保持します。  
4. これにより、冗長なクラスタから最も質の良い特徴点が一つだけ残されます。

## **✨ 効果**

* **マッチング対象の特徴点数を大幅に削減**：冗長な特徴点を除去。  
* **高速化**：特にGPUでの特徴点マッチング処理（例：SuperGlueなど）の入力データ削減による高速化。  
* **精度向上**：冗長性の除去により、誤マッチングの原因となる「非常に似た」特徴点が減少し、精度（特にRANSAC後のインライア数）が向上する可能性があります。

## **⚠️ 依存ライブラリ**

このスクリプトを実行するには、以下のライブラリが必要です。

pip install numpy h5py scipy matplotlib  
\# 任意: 進捗バー表示のため  
pip install tqdm  
# KLD-based Descriptor Filtering

SIFT特徴量を確率分布として扱い、KLDで類似した特徴点を除去するPythonコードです。

```python
import cv2
import numpy as np
import h5py
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import entropy
from scipy.spatial.distance import pdist, squareform
import argparse

# tqdmがあれば使う（なくてもOK）
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

matplotlib.rcParams['font.family'] = 'DejaVu Sans'

def parse_args():
    """コマンドライン引数を解析"""
    parser = argparse.ArgumentParser(description='記述子ベースKLDフィルタリング')
    
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='記述子間KLD閾値（この値未満は類似と判定して削除）')
    parser.add_argument('--method', type=str, default='greedy', 
                        choices=['greedy', 'clustering'],
                        help='除去方法: greedy=貪欲法, clustering=クラスタリング')
    parser.add_argument('--min-features', type=int, default=50,
                        help='フレームごとの最小特徴点数')
    parser.add_argument('--max-compare', type=int, default=10000,
                        help='比較する最大特徴点数（計算量削減のため）')
    parser.add_argument('--input', type=str, 
                        default='./hdf5/panorama_sift_frames.h5',
                        help='入力HDF5ファイル')
    parser.add_argument('--output', type=str,
                        default='./hdf5/panorama_sift_frames_kld_descriptor.h5',
                        help='出力HDF5ファイル')
    
    return parser.parse_args()


def descriptor_to_probability(descriptor):
    """SIFT記述子を確率分布に変換"""
    if descriptor.min() < 0:
        descriptor = descriptor - descriptor.min()
    if descriptor.sum() == 0:
        return np.ones(128) / 128
    prob_dist = descriptor / descriptor.sum()
    prob_dist = prob_dist + 1e-10
    prob_dist = prob_dist / prob_dist.sum()
    return prob_dist


def compute_descriptor_kld(desc_a, desc_b):
    """2つのSIFT記述子間のKLDを計算"""
    prob_a = descriptor_to_probability(desc_a)
    prob_b = descriptor_to_probability(desc_b)
    kld = entropy(prob_a, prob_b)
    return kld


def filter_descriptors_greedy(descriptors, keypoints_data, kld_threshold=0.5, min_features=50):
    """貪欲法による記述子フィルタリング"""
    if descriptors is None or len(descriptors) == 0:
        return keypoints_data
    original_count = len(descriptors)
    if original_count <= min_features:
        return keypoints_data
    responses = keypoints_data[:, 2]
    sorted_indices = np.argsort(responses)[::-1]
    kept_indices = [sorted_indices[0]]
    total_features = original_count - 1
    update_interval = max(1, total_features // 100)
    for i in range(1, original_count):
        if i % update_interval == 0 or i == original_count - 1:
            progress = (i / total_features) * 100
            bar_length = 50
            filled_length = int(bar_length * i // total_features)
            bar = '█' * filled_length + '░' * (bar_length - filled_length)
            print(f'\r    進捗: |{bar}| {progress:.1f}% ({i}/{total_features}) 保持中: {len(kept_indices)}', 
                  end='', flush=True)
        candidate_idx = sorted_indices[i]
        candidate_desc = descriptors[candidate_idx]
        is_unique = True
        for kept_idx in kept_indices:
            kept_desc = descriptors[kept_idx]
            kld = compute_descriptor_kld(candidate_desc, kept_desc)
            if kld < kld_threshold:
                is_unique = False
                break
        if is_unique:
            kept_indices.append(candidate_idx)
    print()
    kept_indices = np.array(kept_indices)
    filtered_data = keypoints_data[kept_indices]
    print(f"    → {len(kept_indices)}個保持 ({len(kept_indices)/original_count*100:.1f}%)")
    return filtered_data


def filter_descriptors_clustering(descriptors, keypoints_data, kld_threshold=0.5, min_features=50, max_compare=10000):
    """クラスタリングベースのフィルタリング"""
    if descriptors is None or len(descriptors) == 0:
        return keypoints_data
    original_count = len(descriptors)
    if original_count <= min_features:
        return keypoints_data
    if original_count > max_compare:
        responses = keypoints_data[:, 2]
        top_indices = np.argsort(responses)[::-1][:max_compare]
        descriptors = descriptors[top_indices]
        keypoints_data_subset = keypoints_data[top_indices]
        print(f"    計算量削減: 上位{max_compare}個を対象")
    else:
        keypoints_data_subset = keypoints_data
    n_features = len(descriptors)
    print(f"    クラスタリングベースフィルタリング開始 ({n_features}個)")
    print("    記述子を確率分布に変換中...")
    prob_dists = np.array([descriptor_to_probability(desc) for desc in descriptors])
    print("    KLD距離行列を計算中...")
    kld_matrix = np.zeros((n_features, n_features))
    total_comparisons = n_features * (n_features - 1) // 2
    comparison_count = 0
    update_interval = max(1, total_comparisons // 100)
    for i in range(n_features):
        for j in range(i+1, n_features):
            kld_ij = entropy(prob_dists[i], prob_dists[j])
            kld_ji = entropy(prob_dists[j], prob_dists[i])
            kld_symmetric = (kld_ij + kld_ji) / 2
            kld_matrix[i, j] = kld_symmetric
            kld_matrix[j, i] = kld_symmetric
            comparison_count += 1
            if comparison_count % update_interval == 0 or comparison_count == total_comparisons:
                progress = (comparison_count / total_comparisons) * 100
                bar_length = 50
                filled_length = int(bar_length * comparison_count // total_comparisons)
                bar = '█' * filled_length + '░' * (bar_length - filled_length)
                print(f'\r    KLD計算: |{bar}| {progress:.1f}% ({comparison_count}/{total_comparisons})', 
                      end='', flush=True)
    print()
    print("    クラスタリング実行中...")
    clusters = []
    assigned = np.zeros(n_features, dtype=bool)
    responses = keypoints_data_subset[:, 2]
    sorted_indices = np.argsort(responses)[::-1]
    for idx in sorted_indices:
        if assigned[idx]:
            continue
        cluster = [idx]
        assigned[idx] = True
        for j in range(n_features):
            if not assigned[j] and kld_matrix[idx, j] < kld_threshold:
                cluster.append(j)
                assigned[j] = True
        clusters.append(cluster)
    print(f"    → {len(clusters)}個のクラスタを検出")
    kept_indices = []
    for cluster in clusters:
        cluster_responses = responses[cluster]
        best_in_cluster = cluster[np.argmax(cluster_responses)]
        kept_indices.append(best_in_cluster)
    kept_indices = np.array(kept_indices)
    filtered_data = keypoints_data_subset[kept_indices]
    print(f"    → {len(kept_indices)}個保持 ({len(kept_indices)/original_count*100:.1f}%)")
    return filtered_data


def main():
    args = parse_args()
    input_hdf5 = Path(args.input)
    output_hdf5 = Path(args.output)
    print("="*70)
    print("  記述子ベースKLDフィルタリング")
    print("="*70)
    if not input_hdf5.exists():
        print(f"\n[エラー] 入力HDF5ファイルが見つかりません: {input_hdf5}")
        return
    output_hdf5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(input_hdf5, 'r') as hf_in:
        panorama_width = int(hf_in.attrs['panorama_width'])
        panorama_height = int(hf_in.attrs['panorama_height'])
        frame_width = int(hf_in.attrs['frame_width'])
        total_frames = int(hf_in.attrs['total_frames'])
        filtered_frames = {}
        total_original_features = 0
        total_filtered_features = 0
        reduction_ratios = []
        for frame_idx in range(1, total_frames + 1):
            dataset_name = f'frame_{frame_idx}'
            if dataset_name not in hf_in:
                filtered_frames[frame_idx] = None
                reduction_ratios.append(0)
                continue
            data = hf_in[dataset_name][:]
            if data.shape[0] == 0:
                filtered_frames[frame_idx] = None
                reduction_ratios.append(0)
                continue
            original_count = data.shape[0]
            total_original_features += original_count
            descriptors = data[:, 3:]
            if args.method == 'greedy':
                filtered_data = filter_descriptors_greedy(descriptors, data, 
                                                          kld_threshold=args.threshold,
                                                          min_features=args.min_features)
            else:
                filtered_data = filter_descriptors_clustering(descriptors, data,
                                                              kld_threshold=args.threshold,
                                                              min_features=args.min_features,
                                                              max_compare=args.max_compare)
            filtered_count = filtered_data.shape[0]
            total_filtered_features += filtered_count
            reduction_ratio = 1 - (filtered_count / original_count) if original_count > 0 else 0
            reduction_ratios.append(reduction_ratio)
            filtered_frames[frame_idx] = filtered_data
        overall_reduction = (1 - total_filtered_features/total_original_features)*100
        with h5py.File(output_hdf5, 'w') as hf_out:
            hf_out.attrs['panorama_width'] = panorama_width
            hf_out.attrs['panorama_height'] = panorama_height
            hf_out.attrs['frame_width'] = frame_width
            hf_out.attrs['total_frames'] = total_frames
            hf_out.attrs['kld_threshold'] = args.threshold
            hf_out.attrs['filtering_method'] = f'descriptor_kld_{args.method}'
            hf_out.attrs['min_features'] = args.min_features
            hf_out.attrs['original_total_features'] = total_original_features
            hf_out.attrs['filtered_total_features'] = total_filtered_features
            if 'panorama_image_small' in hf_in:
                hf_out.create_dataset('panorama_image_small', 
                                      data=hf_in['panorama_image_small'][:],
                                      compression='gzip')
            for frame_idx, filtered_data in filtered_frames.items():
                if filtered_data is not None and filtered_data.shape[0] > 0:
                    dataset_name = f'frame_{frame_idx}'
                    hf_out.create_dataset(dataset_name, data=filtered_data, compression='gzip')
    # グラフ作成
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    frame_numbers = list(range(1, total_frames + 1))
    ax1 = axes[0]
    ax1.bar(frame_numbers, [r*100 for r in reduction_ratios], alpha=0.7, color='purple')
    ax1.axhline(y=overall_reduction, color='red', linestyle='--', label=f'Average ({overall_reduction:.1f}%)', linewidth=2)
    ax1.set_xlabel('Frame Number', fontsize=12)
    ax1.set_ylabel('Reduction Ratio (%)', fontsize=12)
    ax1.set_title(f'Descriptor-based KLD Filtering: Reduction per Frame (threshold={args.threshold})', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    ax2 = axes[1]
    valid_ratios = [r for r in reduction_ratios if r > 0]
    ax2.hist(valid_ratios, bins=30, alpha=0.7, color='orange', edgecolor='black')
    ax2.axvline(x=np.mean(valid_ratios), color='red', linestyle='--', label=f'Mean ({np.mean(valid_ratios)*100:.1f}%)', linewidth=2)
    ax2.set_xlabel('Reduction Ratio', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Distribution of Reduction Ratios', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    output_plot = Path(f"./img/kld_descriptor_filtering_analysis.png")
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_plot, dpi=150)


if __name__ == "__main__":
    main()
