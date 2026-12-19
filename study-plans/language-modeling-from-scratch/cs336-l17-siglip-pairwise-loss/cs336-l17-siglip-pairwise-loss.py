import math
import torch
import torch.nn.functional as F

def siglip_pairwise_loss(image_embeddings, text_embeddings,
                         logit_scale, bias):
    """
    Returns: dictionary containing SigLIP loss, logits, and pair labels
    """
    images = F.normalize(image_embeddings, dim=1)
    texts = F.normalize(text_embeddings, dim=1)
    logits = logit_scale * (images @ texts.transpose(0, 1)) + bias
    batch = logits.shape[0]
    label_rows = []
    total = 0.0
    for i, row in enumerate(logits.tolist()):
        labels = []
        for j, logit in enumerate(row):
            label = 1.0 if i == j else -1.0
            margin = label * logit
            total += max(-margin, 0.0) + math.log1p(math.exp(-abs(margin)))
            labels.append(label)
        label_rows.append(labels)
    return {
        "loss": logits.new_tensor(total / (batch * batch)),
        "logits": logits,
        "pair_labels": logits.new_tensor(label_rows),
    }
