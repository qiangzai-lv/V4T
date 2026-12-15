"""Encode ScanNet class names once on CPU for IGDet text classification."""
import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from mmengine.config import Config
from transformers import AutoModel, AutoTokenizer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='data/pretrain/Qwen3-Embedding-0.6B')
    parser.add_argument('--config', default='configs/igdet/igdet_scannet_qwen3_06b.py')
    parser.add_argument('--reuse-prefix', type=Path,
                        help='Keep an existing ordered vocabulary bit-identical.')
    args = parser.parse_args()
    cfg = Config.fromfile(args.config, import_custom_modules=False)
    classifier = cfg.model.bbox_head.text_classifier
    path = Path(classifier.embedding_path)
    names = list(cfg.class_names)
    aliases = {'showercurtrain': 'shower curtain', 'garbagebin': 'garbage bin'}
    texts = [aliases.get(name, name) for name in names]
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, padding_side='left', local_files_only=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True).eval()
    inputs = tokenizer(texts, padding=True, return_tensors='pt')
    # Left padding puts the final valid token at the same index for every class.
    hidden = model(**inputs, use_cache=False).last_hidden_state[:, -1]
    embeddings = F.normalize(hidden.float(), dim=-1)
    if embeddings.shape != (len(names), classifier.text_dim):
        raise ValueError(f'Unexpected embedding shape {embeddings.shape}')
    if args.reuse_prefix:
        prefix = torch.load(args.reuse_prefix, map_location='cpu', weights_only=True)
        n = len(prefix['class_names'])
        if (prefix['model_name'] != Path(args.model).name or prefix['pooling'] != 'last_token'
                or list(prefix['class_names']) != names[:n] or list(prefix['texts']) != texts[:n]
                or prefix['embeddings'].shape != (n, classifier.text_dim)):
            raise ValueError('Embedding prefix does not match the model and ordered prompts')
        embeddings[:n] = prefix['embeddings']
    torch.testing.assert_close(embeddings.norm(dim=-1), torch.ones(len(names)))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model_name=Path(args.model).name, texts=texts, class_names=names,
                    embeddings=embeddings, pooling='last_token'), path)

    similarities = embeddings @ embeddings.T
    with path.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['class', *names])
        for name, row in zip(names, similarities.tolist()):
            writer.writerow([name, *row])
    print(f'Saved {tuple(embeddings.shape)} text embeddings to {path}')


if __name__ == '__main__':
    main()
