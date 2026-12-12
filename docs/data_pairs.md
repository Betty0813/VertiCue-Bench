Brief description of the paper CHM（Canopy Height Model，CHARLICATE HELCOME MODEL) NAIP（Aeronautical images) match data structure, naming rules, data format and usage methods, and give the basis files.csv Reference to the search。
1. Overview of data
- Each sample is a small piece of space matching it.（chip）Composition：
  - CHM：Crawl height model (fence grid)）
  - NAIP：The same area, near-term aerial images.（RGBN）and mask
- Data for wide geographical features/Vegetation structure mapping and modelling training (training provided)/Authentication/Test Division）。
2. Directory structure (examples)）
- data/chm/
- data/naip/
- docs/metadata/files.csv（Index and Properties Table）
- docs/source_dataset.md（Description Document）
3. File Naming Rules
- CHM：zz_xxxxxx_yyyyyyy_YYYY-MM-DD.tif
- NAIP：zz_xxxxxx_yyyyyyy_YYYY-MM-DD_YYYY-MM-DD.tif
  - zz：UTM Partition Number（zone）
  - x：UTM Easting（6 bits）
  - y：UTM Northing（7 bits）
  - Previous Date As LiDAR Date collected (for CHM），_Other Organiser NAIP Collection date
Pair relations: same sample NAIP Filename Prefix equals CHM Filename (deleted) .tif）And then you’re just gonna have to underline it. NAIP Date。
4. Coordinates and Projection
- From Filename x/y and zz Corresponding WGS84 UTM（EPSG:326XX）
- GeoTIFF Internal Coordinates of Files NAD83 UTM（EPSG:269XX）
- This is a deliberate design: file names are used for uniform indexing（WGS84），Data file use NAD83 Store as Projection
5. CHM Norms
- Meaning：CHM It’s a coronary altitude model, each of which is stored above the ground to the top of the vegetation.（above ground height），Not the surface height, not the cloud reflection strength.。
- This data set specification (single block)chip）：
  - Resolution approximation 1 m，Dimensions 256×256 Like a dollar. 256 m×256 m）
  - Store As 16 Unsigned integer, value as height×100；NoData=65535
  - Coordinate System：NAD83 UTM（EPSG:269XX）；The coordinates in the filename are: WGS84 UTM（EPSG:326XX）
- Conversion when used: Read divided by 100 Get the rice unit height.。
- Information available：
  - Mono/The forest is highly distributed, with maximum spatial distribution./Mean/Number of fractions
  - Crown structure (high and low, forest latency)）、Density and spatial pattern (combined point extraction)/Split）
- Typical limit：
  - Mainly reflecting top of top; lower wood/The vegetation under the forest is difficult to distinguish.
  - It’s easy when the crown is tight.“Sticky”，Splits a single tree and combines a watershed./From Adaptive Window and NAIP Mask support
6. NAIP Norms
- Wave：R（1）、G（2）、B（3）、NIR（4）、mask（5）
Could not display this content outside the flybook document for the time being
- Data type：8 Bit Unsigned Integer（UInt8）
- Resolution: with NAIP Original projection identical (typically) 1 m）；Export time with CHM Area Alignment
- Cover me up.（mask）Syntax：
  - 0 = Invalid (e.g. image missing)/Cloud/Edge）
  - 1 = Validity
- Visually recommend: show only valid images（mask==1），Use custom greyscale/Transparency mask
- tiles：GTiff，Deflate Compress, split 256×256
- NDVI（Normalized Difference Vegetation Index，NDVI is a remote sensing vegetation index calculated using the reflection ratio of the red light to the near infrared band and is widely used to measure the coverage and vitality of the green vegetation on the surface.。
7. Sample plot space size
- Typical size: approximately 256 m × 256 m。
  - CHM: 256×256 pixel × 1.0 m/pixel = 256.0 m × 256.0 m
  - NAIP: 427×427 pixel × 0.6 m/pixel ≈ 256.2 m × 256.2 m
- General method of calculation (any document)）：
  - Like metre size.） = (transform.a, -transform.e)
  - Block size (m)） = (width_px × res_x, height_px × res_y)
- Both are usually projected in the same way (e.g., EPSG:269XX）Strict alignment; if strictly tailored to 256.0 m，Re-sampling/A grid that fixed the target at export transform And dimensions, or right NAIP By CHM It’s... extent Crop。
8. Quick-retrieval and visualization (examples)）
- Pass the filename prefix NAIP and CHM AutoPair：
  - naip_basename.startswith(chm_basename + "_")
- Visualization: Use data/view_chm_naip.py（Interactive image meta-readings are provided mask Show）
- Note: Analysis is ongoing CHM when the value of the image is divided by 100 Convert to rice; in synthesis NAIP RGB , use the band 1/2/3；mask syntax 1 Validity、0 Invalid
import rasterio
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
import matplotlib as mpl

# Global Chinese font and negative sign display settings (priority for Queue)/Bold）
mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
mpl.rcParams['axes.unicode_minus'] = False

# Specify the number of items to be viewed CHM and NAIP Documentation
chm_file = "data/10-381-chm/381/10_739894_3817938_2018-07-11.tif"
naip_file = "data/10-381-naip/381/10_739894_3817938_2018-07-11_2018-07-24.tif"

with rasterio.open(chm_file) as src:
    chm = src.read(1)
    chm_img = np.where(chm == 65535, np.nan, chm) / 100.0

with rasterio.open(naip_file) as src:
    img = src.read([1, 2, 3])
    mask = src.read(5) if src.count >= 5 else None
    img = np.transpose(img, (1, 2, 0))

fig, axs = plt.subplots(1, 3, figsize=(16, 7))

# 3rd permanent value bar at top (initial display)"—"，Do Not Clear, Only Update）
value_texts = [
    fig.text(0.17, 0.885, "—", ha="center", va="bottom", fontsize=15, color="red",
             bbox=dict(boxstyle="round,pad=0.3", fc="w", ec="gray", alpha=0.9)),
    fig.text(0.50, 0.885, "—", ha="center", va="bottom", fontsize=15, color="red",
             bbox=dict(boxstyle="round,pad=0.3", fc="w", ec="gray", alpha=0.9)),
    fig.text(0.83, 0.885, "—", ha="center", va="bottom", fontsize=15, color="red",
             bbox=dict(boxstyle="round,pad=0.3", fc="w", ec="gray", alpha=0.9)),
]

# Subchart Header (separate with numeric bar, not coincide)）
axs[0].set_title('CHM (Crown height)', fontsize=13, pad=12)
axs[1].set_title('NAIP RGB', fontsize=13, pad=12)
axs[2].set_title('NAIP Cover me up.\n(Ash=Validity, White=Invalid)', fontsize=13, pad=12)

# Show three figures
im0 = axs[0].imshow(chm_img, cmap='terrain')
plt.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04, label='Height (Mee.)')
axs[0].set_xlabel('Columns')
axs[0].set_ylabel('Okay.')

im1 = axs[1].imshow(img)
axs[1].axis('off')

if mask is not None:
    # 0=White (Invalid), 1=Ash (Validity)
    mask_cmap = ListedColormap(['white', 'gray'])
    im2 = axs[2].imshow(mask, cmap=mask_cmap, vmin=0, vmax=1)
    plt.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.04, label='Ash=Validity (1)  White=Invalid (0)')
else:
    axs[2].axis('off')

plt.tight_layout(rect=[0, 0.07, 1, 0.92])

# Convert coordinates to pixel index and conduct border checks
def get_rc_from_event(event, array_shape):
    if event.xdata is None or event.ydata is None:
        return None
    row = int(round(event.ydata))
    col = int(round(event.xdata))
    if row < 0 or col < 0 or row >= array_shape[0] or col >= array_shape[1]:
        return None
    return row, col

# Mouse move event: only update the top bar, other columns keep the last value (not cleared)）
def on_move(event):
    ax = event.inaxes
    if ax is None:
        return

    if ax is axs[0]:
        rc = get_rc_from_event(event, chm_img.shape)
        if rc is None:
            return
        r, c = rc
        h = chm_img[r, c]
        if np.isnan(h):
            return
        value_texts[0].set_text(f"Height：{h:.2f} Mee.")
        fig.canvas.draw_idle()
        return

    if ax is axs[1]:
        rc = get_rc_from_event(event, img.shape[:2])
        if rc is None:
            return
        r, c = rc
        r_val, g_val, b_val = img[r, c]
        value_texts[1].set_text(f"R:{r_val}, G:{g_val}, B:{b_val}")
        fig.canvas.draw_idle()
        return

    if (mask is not None) and (ax is axs[2]):
        rc = get_rc_from_event(event, mask.shape)
        if rc is None:
            return
        r, c = rc
        v = int(mask[r, c])
        meaning = "Validity (1, Ash)" if v == 1 else "Invalid (0, White)"
        value_texts[2].set_text(f"Mask: {v} ({meaning})")
        fig.canvas.draw_idle()
        return

# Bind global mouse move event (no window required)/Notes）
fig.canvas.mpl_connect('motion_notify_event', on_move)

plt.show()

9. files.csv Field description (summary)）
files.csv Record each pair. CHM/NAIP the relative path of the：
- Relative Path：CHM and NAIP File Path
- UTM Zone number、x、y：Sample Center Location（WGS84 UTM）
- Date：CHM（LiDAR）and NAIP Collection date
- Main Land Category（dominant land cover）：From NLCD（Subclass Aggregation to Main Class）
- Ecoregion classification（ecoregion）
- Data disaggregation（partition）：train/validate/test（stratified by geoclass, approximately proportional 80/10/10）
- Common geographical group (example)）：
  - water(11), developed(21), barren(31), forest(41), shrubland(52),
  grassland(71), pasture(81), cultivated crop(82), wetland(90)
Full field and definition refer to docs/source_dataset.md With the officials README。
10. Further addressing recommendations
- Batch filter: based on files.csv Read the kind of land you’re concerned with./Division/region
- Data quality: use mask Exclude invalid mitograms;static mitograms and fractions for standardization
- Authentication: random sampling check CHM and NAIP Aligning Space with Borders
11. Common problems（FAQ）
- Why? NAIP Show ash/White？
-If you see anything, mask , note the color used for visualization of this item: Ash=1（Validity），White=0（Invalid）；Different tools/Colours may be opposite, but they must be numerically defined.（1=Validity，0=Invalid）。
-If you’re looking at it... NAIP It’s... RGB Synthetic Images but Whole“Ash./Unleveled”，The common reason is that the region has very few effective mimeas or unusual reading patterns; it is recommended that check number one.5 Wave mask（1=Validity，0=(Invalid) and confirm that only valid images are displayed or counted。
- Why the coordinates do not match the filename？
  - Filename WGS84 UTM（Index），Data adoption NAD83 UTM（Storage）。Projection differences are by design, not error
- CHM How’s the value?？
  - By UInt16 Store and×100，divided by 100 Get Me

- CHM:  The size of the plot is...256.0 m × 256.0 m，The image size is...256×256，The resolution is...1m
    - CHM: 256×256 pixel × 1.0 m/pixel = 256.0 m × 256.0 m
- NAIP:  The size of the plot is...256.2 m × 256.2 m，The image size is...427×427，The resolution is...0.6m
    - NAIP: 427×427 pixel × 0.6 m/pixel ≈ 256.2 m × 256.2 m
