import math
import torch
import torch.nn.functional as F

def symmetric_clip_loss(image_embeddings, text_embeddings, temperature):
    """
    Returns: dictionary containing symmetric loss, similarities, and accuracies
    """
    images = F.normalize(image_embeddings, dim=1)
    texts = F.normalize(text_embeddings, dim=1)
    similarities = images @ texts.transpose(0, 1) / temperature
    rows = similarities.tolist()
    batch = len(rows)
    columns = [[row[index] for row in rows] for index in range(batch)]

    def one_direction(lines):
        loss = 0.0
        correct = 0
        for index, line in enumerate(lines):
            top = max(line)
            total = 0.0
            for value in line:
                total += math.exp(value - top)
            loss += top + math.log(total) - line[index]
            if line.index(top) == index:
                correct += 1
        return loss / batch, correct / batch

    image_loss, image_accuracy = one_direction(rows)
    text_loss, text_accuracy = one_direction(columns)
    return {
        "loss": similarities.new_tensor((image_loss + text_loss) / 2),
        "similarities": similarities,
        "image_to_text_accuracy": similarities.new_tensor(image_accuracy),
        "text_to_image_accuracy": similarities.new_tensor(text_accuracy),
    }
