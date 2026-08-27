# Ablation Table

| Dataset | AblationName | Recall@10 | MRR@10 | nDCG@10 | EM | F1 | Faithfulness |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Natural Questions | nq_quantum_projection | 0.97025 | 0.8981924603174599 | 0.9152565969178895 | 0.3225 | 0.5459340173990118 | None |
| Natural Questions | nq_abl_no_projection | 0.9485 | 0.8534668650793648 | 0.8763143593759944 | 0.3265 | 0.5430821924850178 | None |
| Natural Questions | nq_abl_cosine | 0.97025 | 0.8974904761904758 | 0.9147312481042816 | 0.3365 | 0.5496433343064532 | None |
| Natural Questions | nq_abl_plain_mlp | 0.97325 | 0.8972980158730156 | 0.9153338697496574 | 0.3315 | 0.5519789658997636 | None |
| Natural Questions | nq_abl_pure_state | 0.97125 | 0.9010474206349203 | 0.9176295686934041 | 0.326 | 0.5458082752404916 | None |
| Natural Questions | nq_abl_mmr_diversity | 0.97025 | 0.8989182539682535 | 0.9158057525901447 | 0.3255 | 0.5420899102382045 | None |
