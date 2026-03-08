from torchvision.datasets import Caltech101

top_path = "caltech101/101_ObjectCategories/"
def test_caltech101():
    dataset = Caltech101(root=".", download=True)
    total = len(dataset)
    print(f"Total samples in Caltech101: {total}")
    category_index = -1
    for idx in range(total):
        label_idx = dataset.index[idx]
        if label_idx == 1:
            category_index += 1
        category = dataset.categories[category_index]
        path = top_path + category + "/" + "image_" + str(label_idx).zfill(4) + ".jpg"
        print(path)
        # print(f"Sample {label}: label={label_idx}, category={category}")
        
def main():
    test_caltech101()
    
main()