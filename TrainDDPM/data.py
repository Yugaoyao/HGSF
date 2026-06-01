import os
import numpy as np
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image

def DATAS(datadir, phase):
    data = np.load(datadir + phase + '.npz')
    images = data['images']
    labels = data['labels']
    del data
    return images, labels

class mDataset(Dataset):
    def __init__(self, datadir, transform=None, phase='train'):
        super().__init__()
        self.datadir = datadir
        self.transform = transform
        self.phase = phase
        data = np.load(os.path.join(datadir, phase + '.npz'))
        self.images = data['images']
        self.labels = data['labels']
        self.labels[self.labels < 0] = 0
    
    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[index])
        #label = self.labels[index]
        if self.transform:
            image = self.transform(image)
        return {'images': image}

def get_transform(phase):
    if phase == 'train':
        return transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
            #transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            #transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def load_data(root, dataname, phase, num=0, data_seed=0):
    datadir = os.path.join(root, dataname)
    dataset = mDataset(datadir, phase=phase, transform=get_transform(phase))
    if num > 0:
        partition_idx = np.random.RandomState(data_seed).choice(
            len(dataset), num, replace=False
        )
        dataset = Subset(dataset, partition_idx)

    dataloader = DataLoader(dataset, batch_size=16, shuffle=(phase == 'train'), num_workers=4)
    return dataloader