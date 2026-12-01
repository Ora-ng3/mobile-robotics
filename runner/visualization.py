"""Diagnostic images: terrain classes and collision-free robot-centre positions."""
import cv2
import numpy as np

from .mapping import collision_masks


def accessibility_view(scene, terrain, config):
    masks = collision_masks(terrain, scene['reference'], config)
    image = np.zeros((*terrain['land'].shape, 3), np.uint8)
    image[terrain['arena'] > 0] = (45, 45, 45)  # Sea, too close to a boundary.
    image[terrain['land'] > 0] = (180, 180, 180)  # Land, insufficient clearance.
    image[masks['traveler']['navigation'] == 0] = (65, 185, 75)
    image[masks['ferry']['navigation'] == 0] = (220, 140, 45)
    loaded = np.uint8(masks['loaded']['navigation'] == 0)*255
    contours, _ = cv2.findContours(loaded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, (210, 80, 210), 1)
    for role, observation in scene['observations'].items():
        if observation is None:
            continue
        pixel = tuple(np.rint(scene['reference'].to_pixels(observation['pose'][:2])).astype(int))
        cv2.circle(image, pixel, 6, (255, 255, 255), -1)
        cv2.circle(image, pixel, 4, (20, 30, 240), -1)
        cv2.putText(image, role, (pixel[0]+9, pixel[1]-8), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (255, 255, 255), 2)
    return image
