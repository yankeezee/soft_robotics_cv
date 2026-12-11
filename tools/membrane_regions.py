"""Audit changes in apparent size of four independently detected contrast patches.
IDs are local to one interval. The two thresholds test photometric sensitivity.
"""
import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np

from membrane_probe import best_four, patches, visible_outline, working_frame


def measure(image):
    mask = visible_outline(image)[0]
    if mask is None:
        return [], None
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    found, fit = patches(gray, mask)
    if fit is None:
        return [], None
    center, axes, rotation = fit
    radius = np.mean(axes)
    smooth = cv.GaussianBlur(gray.astype(np.float32), (0, 0), max(1, .017 * radius))
    contrast = cv.GaussianBlur(smooth, (0, 0), .12 * radius) - smooth
    quartet = {id(c) for _, c, _ in best_four(found, fit)}
    regions = []
    for p, contour, sign in found:
        x, y, w, h = cv.boundingRect(contour)
        interior = np.zeros((h, w), np.uint8)
        cv.drawContours(interior, [contour - [x, y]], -1, 1, -1)
        core = np.uint8(interior & (sign * contrast[y:y+h, x:x+w] > 5))
        core_contours, _ = cv.findContours(core, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if not core_contours:
            continue
        core_contour = max(core_contours, key=cv.contourArea)
        areas = np.array([cv.contourArea(contour), cv.contourArea(core_contour)])
        if min(areas) < 12:
            continue
        regions.append(dict(p=p, normalized=(p-center)/radius, sign=sign, areas=areas,
                            head_area=np.prod(axes), selected=id(contour) in quartet,
                            contour=contour, core=core_contour + np.int32([x, y])))
    return regions, fit


def associate(old, regions):
    result = []
    for before in old:
        matches = [r for r in regions if r['sign'] == before['sign'] and
                   np.linalg.norm(r['normalized'] - before['normalized']) < .14]
        if len(matches) != 1:
            return None
        result.append(matches[0])
    if len({id(r) for r in result}) != len(old):
        return None
    return result


def normalized_sizes(regions):
    return np.array([np.sqrt(r['areas'] / r['head_area']) for r in regions])


def audit(video, probe, output):
    with (probe / 'frames.csv').open() as stream:
        table = list(csv.DictReader(stream))
    cap = cv.VideoCapture(str(video))
    if not cap.isOpened() or int(cap.get(cv.CAP_PROP_FRAME_COUNT)) != len(table):
        raise ValueError("Video and probe must have matching frame counts")
    fps = cap.get(cv.CAP_PROP_FPS)
    output.mkdir(exist_ok=False)
    cache = {}

    def fetch(index):
        if index not in cache:
            cap.set(cv.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot read frame {index}")
            image = working_frame(frame)
            regions, fit = measure(image)
            cache[index] = image, regions, fit
        return cache[index]

    try:
        best = {}
        best_seed = None
        with (output / 'seed-audit.csv').open('x', newline='') as stream:
            log = csv.writer(stream)
            log.writerow(('seed', 'first', 'last', 'frames_with_four_matched_regions'))
            for row in table:
                if row['four_layout'] != '1':
                    continue
                t = int(row['frame'])
                _, regions, fit = fetch(t)
                seed = [r for r in regions if r['selected']]
                if len(seed) != 4:
                    continue
                seed.sort(key=lambda r: np.arctan2(r['normalized'][0], -r['normalized'][1]) % (2*np.pi))
                data = {t: seed}
                for step in (-1, 1):
                    last = seed
                    for distance in range(1, 31):
                        j = t + step * distance
                        if not 0 <= j < len(table):
                            break
                        matched = associate(last, fetch(j)[1])
                        if matched is None:
                            break
                        data[j] = matched
                        last = matched
                log.writerow((t, min(data), max(data), len(data)))
                if len(data) > len(best):
                    best, best_seed = data, t
        if not best:
            raise ValueError("No complete four-region interval")
        times = sorted(best)
        start = normalized_sizes(best[times[0]])
        with (output / 'four-regions.csv').open('x', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('frame','nominal_s','seed','local_id','polarity','x_work_px','y_work_px',
                             'area_broad_px2','area_core_px2','head_semiaxes_product_px2',
                             'relative_diameter_broad_change_pct','relative_diameter_core_change_pct'))
            for t in times:
                change = 100 * (normalized_sizes(best[t]) / start - 1)
                for k, r in enumerate(best[t]):
                    writer.writerow((t, round(t/fps,4), best_seed, 'ABCD'[k], r['sign'],
                                     *np.round(r['p'],2), *r['areas'], round(r['head_area'],2),
                                     *np.round(change[k],2)))
        panels = []
        colors = [(20,60,255), (255,100,35), (70,180,35), (220,45,205)]
        display = sorted({times[0],best_seed,times[len(times)//2],times[-1]})
        for t in display:
            im, _, fit = fetch(t)
            marked = im.copy()
            for k, r in enumerate(best[t]):
                cv.drawContours(marked, [r['contour']], -1, colors[k], 2, cv.LINE_AA)
                cv.drawContours(marked, [r['core']], -1, colors[k], 1, cv.LINE_AA)
                cv.putText(marked, 'ABCD'[k], tuple(r['p'].astype(int)),
                           cv.FONT_HERSHEY_SIMPLEX, .58, colors[k], 2, cv.LINE_AA)
            center, axes, _ = fit
            x, y = center.round().astype(int)
            radius = round(max(axes)*1.17)
            roi = np.s_[max(y-radius,0):min(y+radius,im.shape[0]),max(x-radius,0):min(x+radius,im.shape[1])]
            panel = np.hstack([im[roi], marked[roi]])
            panel = cv.resize(panel,(640,round(panel.shape[0]*640/panel.shape[1])))
            header = np.full((28,640,3),245,np.uint8)
            cv.putText(header, f"#{t}   {t/fps:.2f} s   Original / contrast regions (two thresholds)",
                       (6,20), cv.FONT_HERSHEY_SIMPLEX,.49,(25,25,25),1,cv.LINE_AA)
            panels.append(np.vstack([header,panel]))
        if not cv.imwrite(str(output/'four-regions.png'),np.vstack(panels)):
            raise OSError("Preview write failed")
        print('seed',best_seed,'first/last',times[0],times[-1], 'normalized apparent diameter changes',
              np.round(100*(normalized_sizes(best[times[-1]])/start-1),2).tolist())
    finally:
        cap.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video','probe','new_output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cv.setNumThreads(2)
    audit(args.video,args.probe,args.new_output)
