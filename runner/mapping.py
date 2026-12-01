"""Cardboard colour sampling, land masks and footprint collision checks."""
import json
import cv2
import numpy as np
from .configuration import project_path


def average_disk(image, x, y, radius=10):
    """Average BGR over a true circular neighbourhood, clipped at image borders."""
    yy,xx = np.ogrid[:image.shape[0],:image.shape[1]]
    disk = (xx-x)**2+(yy-y)**2 <= radius**2
    if not disk.any():
        raise ValueError('Click outside the image')
    return image[disk].mean(axis=0)


def cardboard_colour_info(settings):
    """Saturation uses a band around the sampled value, rather than a one-sided cutoff."""
    bgr = np.clip(np.rint(settings['cardboard_bgr']),0,255).astype(np.uint8)
    h,s,v = cv2.cvtColor(bgr[None,None],cv2.COLOR_BGR2HSV)[0,0].astype(int)
    # A simple starting heuristic, adjustable in the dashboard for actual lighting.
    automatic = max(10,int(round(.4*s)))
    tolerance = float(settings['saturation_tolerance'])
    return dict(bgr=bgr.tolist(),rgb=bgr[::-1].tolist(),hsv=[int(h),int(s),int(v)],
                saturation_tolerance=tolerance,calculated_saturation_tolerance=automatic,
                saturation_range=[max(0,s-tolerance),min(255,s+tolerance)])


def save_cardboard_sample(sample,config):
    """Persist the measurement in the file read by both notebook and runner."""
    settings = config['segmentation']
    settings['cardboard_bgr'] = sample['bgr']
    info = cardboard_colour_info(settings)
    sample['hsv'] = info['hsv']
    tolerance = info['calculated_saturation_tolerance']
    settings['saturation_tolerance'] = sample['saturation_tolerance'] = tolerance
    path = project_path(settings['sample_file'])
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(sample,indent=2),encoding='utf-8')
    return sample


def sample_cardboard_color(image, radius=10):
    """Click once on cardboard; return location and mean colour. Esc/Q cancels."""
    window = f'Click cardboard: average over {radius} px radius; Esc cancels'
    selected = {}

    def click(event,x,y,flags,param):
        if event == cv2.EVENT_LBUTTONDOWN:
            selected.update(pixel=[int(x),int(y)],radius_px=radius,
                            bgr=average_disk(image,x,y,radius).tolist())

    cv2.namedWindow(window,cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window,min(1280,image.shape[1]),min(720,image.shape[0]))
    cv2.setMouseCallback(window,click)
    try:
        while not selected:
            cv2.imshow(window,image)
            key = cv2.waitKey(20) & 255
            if key in (27,ord('q')) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                return None
    finally:
        cv2.destroyWindow(window)
    bgr = np.uint8([[np.rint(selected['bgr'])]])
    selected['hsv'] = cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV)[0,0].tolist()
    print('Selected pixel:',selected['pixel'],'Mean BGR:',np.round(selected['bgr'],1),
          'HSV:',selected['hsv'])
    return selected


def choose_cardboard_color(image, config):
    """Interactive notebook helper: update the configuration and persist the sample."""
    settings = config['segmentation']
    sample = sample_cardboard_color(image,settings['sample_radius_px'])
    if sample:
        save_cardboard_sample(sample,config)
    return sample


def colour_threshold(image, bgr, settings):
    """Classify cardboard using saturation only; hue and brightness are ignored."""
    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV).astype(float)
    colour = cv2.cvtColor(np.uint8([[np.clip(np.rint(bgr),0,255)]]),cv2.COLOR_BGR2HSV)[0,0]
    mask = np.abs(hsv[:,:,1]-float(colour[1])) <= settings['saturation_tolerance']
    return np.uint8(mask)*255, colour


def ellipse(radius):
    r = max(0,int(np.ceil(radius)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))


def segment_land(image, roles, reference, config):
    s = config['segmentation']
    scale = reference.pixels_per_mm
    raw,colour = colour_threshold(image,s['cardboard_bgr'],s)
    # Hide the Traveler's body, shadows and LEDs using its image-space marker.
    # Keep the Ferry in the sea; the pizzeria only needs its marker restored.
    for role in ('traveler','pizzeria'):
        if role in roles:
            pixels = cv2.perspectiveTransform(np.float32(roles[role]['corners'])[None],
                                              reference.homography)[0]
            zone = np.zeros_like(raw)
            cv2.fillConvexPoly(zone,np.rint(pixels).astype(int),255)
            padding = s.get('robot_padding_mm',40.) if role=='traveler' else s['marker_padding_mm']
            raw[cv2.dilate(zone,ellipse(padding*scale))>0] = 255
    land = cv2.morphologyEx(raw,cv2.MORPH_CLOSE,ellipse(s['closing_mm']*scale/2))
    contours,hierarchy = cv2.findContours(land.copy(),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for contour,item in zip(contours,hierarchy[0]):
            if item[3]>=0 and cv2.contourArea(contour)<s['max_hole_mm2']*scale**2:
                cv2.drawContours(land,[contour],-1,255,cv2.FILLED)
    count,labels,stats,_ = cv2.connectedComponentsWithStats(land)
    land[:] = 0
    for label in range(1,count):
        if stats[label,cv2.CC_STAT_AREA]>=s['min_island_mm2']*scale**2:
            land[labels==label] = 255
    arena = np.zeros_like(land)
    cv2.fillConvexPoly(arena,np.rint(reference.to_pixels(reference.polygon)).astype(int),255)
    land[arena==0] = 0
    edges = cv2.Canny(land,50,150)
    p = config['planning']
    lines = cv2.HoughLinesP(edges,1,np.pi/180,20,
                            minLineLength=p['hough_min_length_mm']*scale,
                            maxLineGap=p['hough_gap_mm']*scale)
    lines = np.empty((0,4)) if lines is None else lines.reshape(-1,4)
    _,islands = cv2.connectedComponents(land)
    return dict(raw=raw,land=land,arena=arena,edges=edges,lines=lines,
                islands=islands,cardboard_hsv=colour)


def blocked_mask(land, arena, radius_px, terrain):
    obstacles = land if terrain=='sea' else 255-land
    obstacles = np.maximum(obstacles,255-arena)
    blocked = cv2.dilate(obstacles,ellipse(radius_px))
    r = int(np.ceil(radius_px))
    if r:
        blocked[:r,:] = blocked[-r:,:] = 255
        blocked[:,:r] = blocked[:,-r:] = 255
    return blocked


def collision_masks(terrain, reference, config):
    p,robots = config['planning'],config['robots']
    result = {}
    for role,kind,radius in [('traveler','land',robots['traveler']['radius_mm']),
                              ('ferry','sea',robots['ferry']['radius_mm']),
                              ('loaded','sea',p['loaded_radius_mm'])]:
        result[role] = dict(
            physical=blocked_mask(terrain['land'],terrain['arena'],radius*reference.pixels_per_mm,kind),
            navigation=blocked_mask(terrain['land'],terrain['arena'],(radius+p['margin_mm'])*reference.pixels_per_mm,kind))
    return result


def point_is_free(point, blocked):
    x,y = np.rint(point).astype(int)
    return 0<=x<blocked.shape[1] and 0<=y<blocked.shape[0] and blocked[y,x]==0


def segment_is_free(a, b, blocked):
    a,b = np.rint(a).astype(int),np.rint(b).astype(int)
    if not point_is_free(a,blocked) or not point_is_free(b,blocked):
        return False
    lo = np.maximum(np.minimum(a,b)-1,0)
    hi = np.minimum(np.maximum(a,b)+2,[blocked.shape[1],blocked.shape[0]])
    line = np.zeros((hi[1]-lo[1],hi[0]-lo[0]),np.uint8)
    cv2.line(line,tuple(a-lo),tuple(b-lo),255,1,cv2.LINE_8)
    return not np.any(blocked[lo[1]:hi[1],lo[0]:hi[0]][line>0])
