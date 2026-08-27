# Ablation Table

| Dataset | AblationName | Recall@10 | MRR@10 | nDCG@10 | EM | F1 | Faithfulness |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HotpotQA | hotpot_quantum_projection | 0.7915 | 0.8652071428571422 | 0.7381746770074122 | 0.331 | 0.4747580504740483 | None |
| HotpotQA | hotpot_abl_no_projection | 0.74475 | 0.8286807539682535 | 0.6881977263045708 | 0.3015 | 0.4335138251597477 | None |
| HotpotQA | hotpot_abl_cosine | 0.79275 | 0.8659321428571423 | 0.7388936683827331 | 0.3375 | 0.4856004373739606 | None |
| HotpotQA | hotpot_abl_plain_mlp | 0.79825 | 0.8636952380952373 | 0.7403105948702358 | 0.334 | 0.48115846642146737 | None |
| HotpotQA | hotpot_abl_pure_state | 0.794 | 0.8652817460317455 | 0.739752339079312 | 0.3345 | 0.4814813583311089 | None |
| HotpotQA | hotpot_abl_no_bridge | 0.79325 | 0.866937301587301 | 0.7399251069677394 | 0.326 | 0.46883599512532664 | None |
| HotpotQA | hotpot_abl_mmr_diversity | 0.7915 | 0.8656607142857138 | 0.7381211365027759 | 0.3295 | 0.4775582378623545 | None |
