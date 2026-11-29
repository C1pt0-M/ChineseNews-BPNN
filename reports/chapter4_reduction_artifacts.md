# 第四章特征降维补充材料

- [七种配置的五种子汇总](../results/reduction_experiment_summary.csv)使用种子 42–46。卡方 2,000 维的后四个种子位于 [results/runs](../results/runs)，SVD 100 和 200 维的后四个种子位于 [results/svd_multiseed_rerun](../results/svd_multiseed_rerun)。
- [验证集预测计时](../results/reduction_inference_benchmark.csv)使用单独的种子 47。训练记录见 [results/reduction_timing_seed47_reference](../results/reduction_timing_seed47_reference)。预测先预热一次，再对 3,184 条已完成特征变换的验证样本重复预测 20 次并取中位数。
- [第四章特征降维曲线](figures/chapter4_feature_f1.pdf)使用五种子均值与样本标准差。

在已安装项目依赖的独立检出中，可通过以下 PowerShell 命令重新生成种子 47 的模型和计时。首次运行将产物写入新的 results/reduction_timing_seed47 目录。计时脚本会更新本地的预测计时 CSV。

```powershell
$env:OMP_NUM_THREADS = '20'
$env:MKL_NUM_THREADS = '20'
python train_bp.py --all --seeds 47 --output-root results/reduction_timing_seed47
python benchmark_reduction_inference.py
```
