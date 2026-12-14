_base_ = ['./igdet_scannet_recon_attn_fps_local_mini10.py']

model = dict(
    bbox_head=dict(
        text_classifier=dict(
            embedding_path='data/pretrain/text_embeddings/scannet18_qwen3_0.6b_1024.pth',
            class_names=_base_.class_names,
            text_dim=1024,
            temperature=0.07,
            prior_prob=0.01)))
