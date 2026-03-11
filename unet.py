import copy
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from nets.unet import Unet as UnetNetwork
from utils.utils import cvtColor, preprocess_input, resize_image


class UnetInference(object):
    """
    U-Net Inference class for extracting ice layers and bedrock interfaces.
    Designed for seamless integration with dual-model splitting workflows.
    """
    _defaults = {
        # Default model path. Can be dynamically overridden during initialization.
        "model_path": './weights/default_weights.pth',
        # Number of classes: background + target features
        "num_classes": 2,
        # Backbone network used
        "backbone": "vgg",
        # Input image size (Height, Width)
        "input_shape": [512, 512],
        # Visualization type: 0: Blend with original; 1: Mask only; 2: Background removed
        "mix_type": 1,
        # Use GPU for inference
        "cuda": True,
    }

    def __init__(self, **kwargs):
        self.__dict__.update(self._defaults)

        # Override default attributes with kwargs (crucial for loading top/bottom weights dynamically)
        for name, value in kwargs.items():
            setattr(self, name, value)

        # ---------------------------------------------------------
        # Output Color Palette configuration (White background, Black lines)
        # Index 0: Background -> White (255, 255, 255)
        # Index 1: Target Feature 1 (e.g., Ice layers) -> Black (0, 0, 0)
        # Index 2: Target Feature 2 (e.g., Bedrock, if multi-class) -> Black (0, 0, 0)
        # ---------------------------------------------------------
        self.colors = [(255, 255, 255), (0, 0, 0), (0, 0, 0)]

        self.load_model()

    def load_model(self):
        """ Initialize the U-Net architecture and load pretrained weights. """
        self.net = UnetNetwork(num_classes=self.num_classes, backbone=self.backbone)
        device = torch.device('cuda' if torch.cuda.is_available() and self.cuda else 'cpu')

        # Load weights into the model
        state_dict = torch.load(self.model_path, map_location=device)
        self.net.load_state_dict(state_dict)
        self.net = self.net.eval()

        if self.cuda:
            self.net = nn.DataParallel(self.net).cuda()
        print(f'Model successfully loaded from: {self.model_path}')

    def detect_image(self, image):
        """ Perform pixel-level segmentation on a single PIL image. """
        # Ensure image is in RGB format
        image = cvtColor(image)
        old_img = copy.deepcopy(image)
        original_h, original_w = np.array(image).shape[0], np.array(image).shape[1]

        # Resize image without distortion (pads with gray bars if necessary)
        image_data, nw, nh = resize_image(image, (self.input_shape[1], self.input_shape[0]))

        # Preprocessing: normalize, transpose axes, and add batch dimension
        image_data = np.expand_dims(np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)), 0)

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()

            # Forward pass
            pr = self.net(images)[0]

            # Get probability map and crop out the padding (gray bars)
            pr = F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy()
            pr = pr[int((self.input_shape[0] - nh) // 2): int((self.input_shape[0] - nh) // 2 + nh), \
                 int((self.input_shape[1] - nw) // 2): int((self.input_shape[1] - nw) // 2 + nw)]

            # Resize predicted mask back to original image dimensions
            pr = cv2.resize(pr, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
            pr = pr.argmax(axis=-1)

        # Post-inference visualization formatting
        if self.mix_type == 0:
            seg_img = np.reshape(np.array(self.colors, np.uint8)[np.reshape(pr, [-1])], [original_h, original_w, -1])
            image = Image.fromarray(np.uint8(seg_img))
            image = Image.blend(old_img, image, 0.3)  # Blend predicted mask with raw image
        elif self.mix_type == 1:
            # Directly map predictions to the defined colors (generating the white-background/black-line output)
            seg_img = np.reshape(np.array(self.colors, np.uint8)[np.reshape(pr, [-1])], [original_h, original_w, -1])
            image = Image.fromarray(np.uint8(seg_img))
        elif self.mix_type == 2:
            seg_img = (np.expand_dims(pr != 0, -1) * np.array(old_img, np.float32)).astype('uint8')
            image = Image.fromarray(np.uint8(seg_img))

        return image

    def get_FPS(self, image, test_interval=100):
        """ Measure raw inference speed (FPS) for benchmarking. """
        image = cvtColor(image)
        image_data, _, _ = resize_image(image, (self.input_shape[1], self.input_shape[0]))
        image_data = np.expand_dims(np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)), 0)

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()

            t1 = time.time()
            for _ in range(test_interval):
                self.net(images)
            t2 = time.time()

        return (t2 - t1) / test_interval