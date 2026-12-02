# Data Factory — To-Buy / Commercial License Wishlist

Updated: 2026-12-02 06:16 UTC | Total items: 5

Items below were **excluded from the free commercial fine-tune pool** because they are paid, gated, non-commercial (NC/RAIL-M), or have unclear/custom licenses.

| Priority | Category | Title | License | Reason / Action | URL |
|---|---|---|---|---|---|
| high | `cyber_yellow` | AetherPrior/c_cwe_GRPO | `mit` | README Generation section explicitly states Model: gpt-5.4-mini (OpenAI proprietary teacher) despite MIT tag | https://huggingface.co/datasets/AetherPrior/c_cwe_GRPO |
| high | `cyber_yellow` | AetherPrior/python_cwe_GRPO | `apache-2.0` | Built from the same AetherPrior simple_gen 6_rewritten_guidelines pipeline (gpt-5.4-mini) despite Apache-2.0 tag | https://huggingface.co/datasets/AetherPrior/python_cwe_GRPO |
| high | `cyber_yellow` | regularpooria/CVE_CWE_Software_Mapping_Dataset | `apache-2.0` | README states dataset merges zefang-liu/cve-and-cwe-mapping-dataset (Kaggle CC-BY-NC-SA-4.0 Non-Commercial ShareAlike) despite Apache-2.0 tag | https://huggingface.co/datasets/regularpooria/CVE_CWE_Software_Mapping_Dataset |
| high | `cyber_red` | neuralchemy/Prompt-injection-dataset | `apache-2.0` | README Data Sources table bundles WildGuard / JudgeComparison (Research / gated allenai/wildguardmix GPT-4 synthetic taint) under Apache-2.0 tag | https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset |
| high | `cyber_red` | neuralchemy/prompt-injection-technique | `apache-2.0` | Built on the same WildGuard-tainted neuralchemy/Prompt-injection-dataset corpus with Qwen2.5-14B relabeling despite Apache-2.0 tag | https://huggingface.co/datasets/neuralchemy/prompt-injection-technique |
