import numpy as np
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
from scipy import ndimage


# ================================
# binarization
def binarize(image, threshold=128):
    return (image >= threshold).astype(int)


# ================================
# boundary extraction
def boundary_extraction(image):
    rows, cols = image.shape
    boundry = np.zeros_like(image)
    
    for i in range(1, rows-1):
        for j in range(1, cols-1):
            
            if binary_image[i][j] == 1:  #if it's a foreground pixel, get its 3x3 neighborhood
                neighbor = binary_image[i-1:i+2, j-1:j+2]
                
                if np.any(neighbor == 0): #if any of the neighbors is a background pixel, it's a boundary pixel
                    boundry[i][j] = 1
    
    return boundry

# ================================
# Edge thinning (Zhang-Suen Thinning Algorithm)
def thinning(image): # Zhang-Suen Thinning Algorithm , so that we can get the skeleton of the boundary so that we can get the chain code more accurately and it does not go in an infinite loop
    img = image.copy()
    changing = True

    while changing:
        changing = False
        to_remove = []

        rows, cols = img.shape

        # Step 1 - Mark pixels for removal
        for i in range(1, rows-1):
            for j in range(1, cols-1):
                if img[i][j] != 1: # if it's not a foreground pixel, skip
                    continue

                # Get the 8 neighbors , curent pixel is P1
                P2 = img[i-1][j]
                P3 = img[i-1][j+1]
                P4 = img[i][j+1]
                P5 = img[i+1][j+1]
                P6 = img[i+1][j]
                P7 = img[i+1][j-1]
                P8 = img[i][j-1]
                P9 = img[i-1][j-1]

                neighbors = [P2,P3,P4,P5,P6,P7,P8,P9]

                N = sum(neighbors) # ensures pixel is neither isolated nor fully surrounded.

                S = sum((neighbors[k] == 0 and neighbors[(k+1)%8] == 1) # ensures connectivity; only simple boundary pixels are removed.
                        for k in range(8))

                if (2 <= N <= 6 and
                    S == 1 and
                    P2 * P4 * P6 == 0 and
                    P4 * P6 * P8 == 0):
                    to_remove.append((i,j))

        if to_remove:
            changing = True
            for i,j in to_remove:
                img[i][j] = 0

        to_remove = []
 
        # Step 2 
        for i in range(1, rows-1):
            for j in range(1, cols-1):
                if img[i][j] != 1:
                    continue

                P2 = img[i-1][j]
                P3 = img[i-1][j+1]
                P4 = img[i][j+1]
                P5 = img[i+1][j+1]
                P6 = img[i+1][j]
                P7 = img[i+1][j-1]
                P8 = img[i][j-1]
                P9 = img[i-1][j-1]

                neighbors = [P2,P3,P4,P5,P6,P7,P8,P9]

                N = sum(neighbors)

                S = sum((neighbors[k] == 0 and neighbors[(k+1)%8] == 1)
                        for k in range(8))

                if (2 <= N <= 6 and
                    S == 1 and
                    P2 * P4 * P8 == 0 and
                    P2 * P6 * P8 == 0):
                    to_remove.append((i,j))

        if to_remove:
            changing = True
            for i,j in to_remove:
                img[i][j] = 0

    return img

# ================================
# utility function to show images
def show_images(images, titles):
    plt.figure(figsize=(10, 4))
    
    for i in range(len(images)):
        plt.subplot(1, len(images), i+1)
        plt.imshow(images[i] * 255, cmap='gray')
        plt.title(titles[i])
        plt.axis('off')
    
    plt.show()

# ================================
# Chain code
def get_chain_code(boundary_image):
    rows, cols = boundary_image.shape
    
    # 0: E, 1: NE, 2: N, 3: NW, 4: W, 5: SW, 6: S, 7: SE
    directions = [(0, 1), (-1, 1), (-1, 0), (-1, -1), 
                  (0, -1), (1, -1), (1, 0), (1, 1)]
    
    # Find first boundary pixel
    start_point = None
    for i in range(rows):
        for j in range(cols):
            if boundary_image[i][j] == 1:
                start_point = (i, j)
                break
        if start_point: 
            break
        
    if not start_point:
        return []

    chain_code = []
    curr_point = start_point
    visited = set()
    
    # Trace boundary
    while True:
        visited.add(curr_point)
        found_next = False
        
        for code, (dr, dc) in enumerate(directions):
            neighbor = (curr_point[0] + dr, curr_point[1] + dc)
            
            if (0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols and 
                boundary_image[neighbor[0]][neighbor[1]] == 1 and 
                neighbor not in visited):
                
                chain_code.append(code) 
                curr_point = neighbor
                found_next = True
                break
        
        if not found_next:
            break
            
    return chain_code

def get_chain_code_simple(boundary_image):
    rows, cols = boundary_image.shape
    # Clockwise order
    directions = [(0, 1), (1, 1), (1, 0), (1, -1),
                  (0, -1), (-1, -1), (-1, 0), (-1, 1)]
    
    visited = set()
    all_chain_codes = []
    
    def trace_from_start(start):
        """Trace a single continuous path"""
        path = []
        curr = start
        prev_dir = 4
        
        while True:
            if curr in visited:
                if curr == start and len(path) > 2:
                    return path
                break
                
            visited.add(curr)
            r, c = curr
            
            # Find next point in clockwise order
            found = False
            for offset in range(8):
                dir_idx = (prev_dir + 5 + offset) % 8
                dr, dc = directions[dir_idx]
                nr, nc = r + dr, c + dc
                neighbor = (nr, nc)
                
                if (0 <= nr < rows and 0 <= nc < cols and
                    boundary_image[nr][nc] == 1):
                    
                    if neighbor not in visited:
                        path.append(dir_idx)
                        curr = neighbor
                        prev_dir = dir_idx
                        found = True
                        break
                    elif neighbor == start and len(path) > 2:
                        path.append(dir_idx)
                        return path
            
            if not found:
                break
        
        return path
    
    # Find start points (endpoints or junction points)
    for i in range(rows):
        for j in range(cols):
            if boundary_image[i][j] == 1:
                # Check if this is an endpoint or start of a new branch
                neighbor_count = 0
                for dr, dc in directions:
                    nr, nc = i + dr, j + dc
                    if (0 <= nr < rows and 0 <= nc < cols and
                        boundary_image[nr][nc] == 1):
                        neighbor_count += 1
                
                # Start from endpoints or points with few neighbors
                if neighbor_count <= 2 and (i, j) not in visited:
                    path = trace_from_start((i, j))
                    if path:
                        all_chain_codes.append(path)
    
    # Handle any remaining points (like closed loops without clear start)
    for i in range(rows):
        for j in range(cols):
            if boundary_image[i][j] == 1 and (i, j) not in visited:
                path = trace_from_start((i, j))
                if path:
                    all_chain_codes.append(path)
    
    return all_chain_codes


def normalize_start_point(chain_code):
    """
    Rotate the chain code to start from the smallest integer interpretation
    This makes it start-point invariant
    """
    if not chain_code or len(chain_code) == 0:
        return []
    
    # Create all possible rotations
    n = len(chain_code)
    rotations = [chain_code[i:] + chain_code[:i] for i in range(n)]
    
    # Choose the smallest lexicographically
    normalized = min(rotations)
    return normalized


def get_first_difference(chain_code):
    """
    Convert chain code to first difference representation
    This makes it rotation invariant
    """
    if not chain_code or len(chain_code) < 2:
        return chain_code
    
    n = len(chain_code)
    first_diff = []
    
    for i in range(n):
        # Calculate circular difference (next - current) mod 8
        diff = (chain_code[(i + 1) % n] - chain_code[i]) % 8
        first_diff.append(diff)
    
    return first_diff


def get_shape_number(chain_code):

    if not chain_code or len(chain_code) == 0:
        return []
    
    # Step 1: Get first difference
    first_diff = get_first_difference(chain_code)
    
    # Step 2: Normalize the start point
    shape_number = normalize_start_point(first_diff)
    
    return shape_number


def get_all_shape_numbers(all_chain_codes):
    
    shape_numbers = []
    for chain in all_chain_codes:
        if chain and len(chain) > 0:
            shape_num = get_shape_number(chain)
            shape_numbers.append(shape_num)
    return shape_numbers


# ================================
# MAIN 
if __name__ == "__main__":
    import os

    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()

    # Create output folder in the same directory
    output_dir = os.path.join(script_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    # Ask user for number of samples to process
    num_samples = int(input("Enter number of MNIST samples to process: "))

    # Initialize storage for features and labels
    all_features = []
    all_labels = []
    
    # store shape numbers separately for later comparison
    all_shape_features = []

    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    for idx in range(num_samples):
        image = x_train[idx]
        label = y_train[idx]

        binary_image = binarize(image)
        boundary = boundary_extraction(binary_image)
        thin_boundary = thinning(boundary)
        chain_result = get_chain_code_simple(thin_boundary)
        
        # Convert to shape numbers
        shape_numbers = get_all_shape_numbers(chain_result)
        
        # Flatten chain codes for storage (original)
        feature_vector = [code for component in chain_result for code in component]
        
        # Flatten shape numbers for storage (invariant features)
        shape_vector = [num for component in shape_numbers for num in component]
        
        all_features.append(feature_vector)
        all_labels.append(label)
        all_shape_features.append(shape_vector)
        
        # Print nicely in console
        print(f"\n{'='*50}")
        print(f"Sample {idx} - Label: {label}")
        print(f"{'='*50}")
        print(f"Original Chain Code Length: {len(feature_vector)}")
        print(f"Original Chain Code (first 50): {feature_vector[:50]}{'...' if len(feature_vector) > 50 else ''}")
        print(f"\nShape Number Length: {len(shape_vector)}")
        print(f"Shape Number (first 50): {shape_vector[:50]}{'...' if len(shape_vector) > 50 else ''}")
        

    # Pad sequences so that all features have the same length
    max_len_original = max(len(f) for f in all_features) if all_features else 0
    max_len_shape = max(len(f) for f in all_shape_features) if all_shape_features else 0
    
    # Create feature matrices
    if max_len_original > 0:
        features_matrix = np.zeros((num_samples, max_len_original + 1), dtype=int)  # +1 column for label
        for i, f in enumerate(all_features):
            features_matrix[i, :len(f)] = f
            features_matrix[i, -1] = all_labels[i]  # put label in last column
    
    if max_len_shape > 0:
        shape_matrix = np.zeros((num_samples, max_len_shape + 1), dtype=int)  # +1 column for label
        for i, f in enumerate(all_shape_features):
            shape_matrix[i, :len(f)] = f
            shape_matrix[i, -1] = all_labels[i]  # put label in last column

    # Save original features
    if max_len_original > 0:
        original_path = os.path.join(output_dir, "original_chain_features.txt")
        np.savetxt(original_path, features_matrix, fmt='%d')
        print(f"\nOriginal features saved to: {original_path}")
    
    # Save shape number features
    if max_len_shape > 0:
        shape_path = os.path.join(output_dir, "shape_number_features.txt")
        np.savetxt(shape_path, shape_matrix, fmt='%d')
        print(f"Shape number features saved to: {shape_path}")
    
    print(f"\nProcessing complete!")
    