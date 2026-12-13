> **English translation** of [`preregistration/m3_reproduction/预先设定_M3_复现视频协议_20261210.md`](../../m3_reproduction/%E9%A2%84%E5%85%88%E8%AE%BE%E5%AE%9A_M3_%E5%A4%8D%E7%8E%B0%E8%A7%86%E9%A2%91%E5%8D%8F%E8%AE%AE_20261210.md).  
> SHA-256 of that file (public copy): `5ee8d54ff59d226fd7a88bfab494612cf3b5617336446c3610a992cc85323abb`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Pre-specification: M3 — reproducing the video protocol of [1] ([internal remark removed])

Written: 2026-12-10 18:15 KST (the file-system time is authoritative), before the main training started (before this, only a 48-clip timing trial and an 8-clip pipeline smoke test had been run, and no accuracy had been looked at). This analysis is descriptive and has no decision criteria; it is reported whatever the result.

## Setting
- CREMA-D fold 0 (the same actor split as in the main paper: 63 training, 9 validation and 19 test actors; 5,159 training / 732 validation / 1,551 test clips).
- Video: frozen V-JEPA ViT-H/16 (384 px), 8 segments × 16 frames per clip (stride 4), all 8×4,608 = 36,864 tokens; during training, in every epoch each segment independently gets random resized cropping (scale 0.08–1, ratio 3/4–4/3), RandAugment (4 operations, magnitude 7) and random erasing (p=0.25), with on-the-fly encoding and no cache; at test time, 3 spatial views (start/middle/end along the long side), with the probabilities averaged. Differences from [1]: RandAugment uses the torchvision implementation, approximating rand-m7-n4 of [1]; model selection uses the 9 validation actors ([1] selects the best epoch on the test fold itself; we also report that convention, clearly labelled).
- UV: the attentive probe of [1] (1 query, 16 heads, depth 1), AdamW, learning rate 1e-3, weight decay 0.01, cosine annealing to 0, no warm-up, batch size 4, 20 epochs, bf16.
- F1: joint concatenation; the video branch uses the same full-token attentive pooling (projected to 256 dimensions), and the audio branch is as in the main paper (cached WavLM-Large features, standardized); trained jointly with UV, sharing the same encoding pass and the same optimization settings.
- F4: two-stage gate (λ=0, no u); stage 1 consists of UA trained with the main-paper recipe and the UV selected by validation UAR (frozen); stage 2 is trained with the main-paper recipe on cached pooled UV representations (2 random augmented views of the training set), 3 seeds.
- Missing modality: for audio, the training-set mean (zero after standardization); for video, the per-dimension mean of the training-set tokens (the same for all token positions).

## Reported quantities
1. UAR of UV, F1 and F4 on the fold-0 test set (epoch selected on validation; also the last epoch, and the best test epoch following the convention of [1]).
2. Mean gap mean(ρᵐ−ρʰˢ), unimodal term mean(ρⁱⁿᶠᵒ−ρʰ) and fusion term mean(ρᵐ−ρⁱⁿᶠᵒ) of F1 and F4, with cluster-bootstrap 95% CIs over the 19 test actors (10,000 resamples).
3. Side-by-side comparison with the corresponding values of the main-paper configuration (cached features, ViT-H v3) on the same fold and the same test clips.

## Budget
[internal remark removed]

[Tr.: [1] is the V-JEPA facial-expression paper of Eing et al., called M1 in the stage-1 project plan and reference [1] in the paper. "M3" in the title labels a point of the request that prompted this analysis, as in the stage-7 file.]
