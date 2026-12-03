def image_histogram(image):
    counts = [0] * 256
    for row in image:
        for pixel in row:
            counts[pixel] += 1
    return [[intensity, count] for intensity, count in enumerate(counts) if count]