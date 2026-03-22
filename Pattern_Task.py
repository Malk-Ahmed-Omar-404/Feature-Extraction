import os
script_dir = os.path.dirname(os.path.abspath(__file__))
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.datasets import mnist
import numpy as np

# ================================
# Improved Binarization
def binarize(image, threshold=128):
    return (image >= threshold).astype(int)

# ================================
# Divide into blocks with padding
def divide_into_blocks(image, v_blocks, h_blocks):
    h, w = image.shape

    pad_h = (v_blocks - h % v_blocks) % v_blocks
    pad_w = (h_blocks - w % h_blocks) % h_blocks

    padded_image = np.pad(image, ((0, pad_h), (0, pad_w)), mode='edge')

    new_h, new_w = padded_image.shape
    block_height = new_h // v_blocks
    block_width = new_w // h_blocks

    blocks = []
    for i in range(v_blocks):
        for j in range(h_blocks):
            start_row = i * block_height
            end_row = start_row + block_height
            start_col = j * block_width
            end_col = start_col + block_width
            block = padded_image[start_row:end_row, start_col:end_col]
            blocks.append(block)
    return blocks

# ================================
def centroid(block):
    all_pixel_values = np.sum(block)
    if all_pixel_values == 0:
        return (block.shape[1] / 2, block.shape[0] / 2)

    rows, cols = block.shape
    y_idx, x_idx = np.indices((rows, cols))

    mean_x = np.sum(x_idx * block) / all_pixel_values
    mean_y = np.sum(y_idx * block) / all_pixel_values

    return (mean_x, mean_y)

# ================================
def print_feature_vectors(feature_vectors, labels, num_to_print=5, v_blocks=4, h_blocks=7, filename=None):
    file = open(filename, 'w') if filename else None

    for idx in range(num_to_print):
        fv = feature_vectors[idx]
        label = labels[idx]
        header = f"Image {idx+1} - Label: {label}"
        print(header)
        if file: file.write(header + '\n')

        fv_matrix = [fv[i:i+2] for i in range(0, len(fv), 2)]

        for i in range(v_blocks):
            row_blocks = fv_matrix[i*h_blocks:(i+1)*h_blocks]
            row_str = " | ".join(f"({x:.2f}, {y:.2f})" for x, y in row_blocks)
            print(row_str)
            if file: file.write(row_str + '\n')

        print("-" * 100)
        if file: file.write("-" * 100 + '\n')

    if file:
        file.close()
        print(f"Output written to {filename}")

# ================================
def process_dataset(images, labels, v_blocks, h_blocks):
    all_feature_vectors = []
    all_labels = []

    for i in range(len(images)):
        blocks = divide_into_blocks(images[i], v_blocks, h_blocks)
        feature_vector = []
        for block in blocks:
            feature_vector.extend(centroid(block))
        all_feature_vectors.append(feature_vector)
        all_labels.append(labels[i])

    return all_feature_vectors, all_labels

# ================================
if __name__ == "__main__":

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # User chooses samples
    max_samples = int(input("Enter number of samples to use (0 for all): "))
    if max_samples != 0:
        x_train = x_train[:max_samples]
        y_train = y_train[:max_samples]

    # Binarization
    x_trainBinary = np.array([binarize(img) for img in x_train])

    v_blocks = int(input("Enter number of vertical blocks: "))
    h_blocks = int(input("Enter number of horizontal blocks: "))

    print("[v =", v_blocks, ", h =", h_blocks, "]")

    all_feature_vectors, all_labels = process_dataset(x_trainBinary, y_train, v_blocks, h_blocks)

    filename = os.path.join(script_dir, "feature_vectors.txt")
    
    print_feature_vectors(all_feature_vectors, all_labels,
                          num_to_print = max_samples,
                          v_blocks=v_blocks,
                          h_blocks=h_blocks,
                          filename=filename)

    print("Number of images:", len(all_feature_vectors))
    print("Blocks per image:", v_blocks * h_blocks)

    # OPTIONAL: divide into classes
    classes = {i: [] for i in range(10)}
    for fv, label in zip(all_feature_vectors, all_labels):
        classes[label].append(fv)

    print("Samples in class 0:", len(classes[0]))
    print("Samples in class 1:", len(classes[1]))
    print("Samples in class 2:", len(classes[2]))
    print("Samples in class 3:", len(classes[3]))
    print("Samples in class 4:", len(classes[4]))
    print("Samples in class 5:", len(classes[5]))
    print("Samples in class 6:", len(classes[6]))
    print("Samples in class 7:", len(classes[7]))
    print("Samples in class 8:", len(classes[8]))
    print("Samples in class 9:", len(classes[9]))