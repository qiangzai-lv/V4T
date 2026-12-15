_base_ = ['./igdet_embodiedscan_aabb_selected97.py']

# Generate once with tools/generate_text_embeddings.py --config <this file>.
model = dict(
    vggt_omega_checkpoint='data/pretrain/vggt_omega_1b_512.pt',
    fast_recon_sampling=True,
    bbox_head=dict(
        text_classifier=dict(
            embedding_path=(
                'data/pretrain/text_embeddings/embodiedscan97_qwen3_0.6b_1024.pth'),
            class_names=_base_.class_names,
            text_dim=1024,
            temperature=0.07,
            prior_prob=0.01)))

# MMEngine uses an exclusive end. Reach the base LR after eight updates.
param_scheduler = [
    dict(type='LinearLR', start_factor=0.05, by_epoch=False, begin=0, end=9),
    *_base_.param_scheduler,
]
