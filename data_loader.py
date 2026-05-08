import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class DUTSDataset(Dataset):
    def __init__(self, image_dir, mask_dir, image_size=224):
        self.image_dir  = image_dir
        self.mask_dir   = mask_dir
        self.image_size = image_size
        self.images     = sorted(os.listdir(image_dir))

        self.image_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std =[0.229, 0.224, 0.225]),
        ])

        self.mask_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name  = self.images[idx]
        img_path  = os.path.join(self.image_dir, img_name)

        mask_name = os.path.splitext(img_name)[0] + '.png'
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = Image.open(img_path).convert("RGB")
        mask  = Image.open(mask_path).convert("L")

        return self.image_transform(image), self.mask_transform(mask)
