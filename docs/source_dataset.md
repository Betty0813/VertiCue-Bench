Canopy height model and NAIP imagery pairs across CONUS
=======================================================

A collection of tar files for canopy height model and NAIP imagery chips across
CONUS. A detailed description of this dataset is available at
https://doi.org/10.1101/2024.12.24.630202

Tar files are organized hierarchically by UTM zone and the first three digits of
the y (UTM northing) coordinate of the sampling location. File naming and other
information:


CHM
---
zz_xxxxxx_yyyyyyy_YYYY-MM-DD.tif
zz = utm zone
x = x coordinate (UTM easting)
y = y coordinate (UTM northing)
YYYY = four digit year of lidar acquisition
MM = two digit month of lidar acquisition
DD = two digit day of lidar acquisition

CHM GeoTiffs are scaled by 100 and stored as a single band 16-bit integer, with
a no data value of 65535.

Coordinates in the file name are in the WGS84 datum (CRS EPSG:326XX), while the
GeoTiffs themselves are in the NAD83 datum (CRS EPSG:269XX). This is
intentional.


NAIP
----
zz_xxxxxx_yyyyyyy_YYYY-MM-DD_YYYY-MM-DD.tif
zz = utm zone
x = x coordinate (UTM easting)
y = y coordinate (UTM northing)
YYYY = four digit year of lidar acquisition
MM = two digit month of lidar acquisition
DD = two digit day of lidar acquisition
YYYY = four digit year of NAIP acquisition
MM = two digit month of NAIP acquisition
DD = two digit day of NAIP acquisition

Coordinates in the file name are in the WGS84 datum (CRS EPSG:326XX), while the
GeoTiffs themselves are in the NAD83 datum (CRS EPSG:269XX). This is
intentional.

NAIP GeoTiffs are stored as five bands (RGBN plus a 'mask' band) 8-bit integers.
A mask value of 0 indicates an invalid pixel; a value of 1 indicates a valid
pixel. 


[files.csv](metadata/files.csv) lists the relative path of each pair; UTM zone, x and y
coordinate of the sampling location; date of CHM and NAIP acquisition; sampling
location dominant land cover and ecoregion classification; and an assigned
partition of train, validate, or test (stratified by dominant land cover and
ecoregion classification; partitioned 80, 10, and 10%, respectively). Land cover
classes were derived from NLCD; subclasses were aggregated to their dominant
class (i.e., deciduous, evergreen, and mixed forest were aggregated to forest),
with the exception of pasture and cultivated crops.

| land_cover      | value |
|-----------------|-------|
| water           | 11    |
| developed       | 21    |
| barren          | 31    |
| forest          | 41    |
| shrubland       | 52    |
| grassland       | 71    |
| pasture         | 81    |
| cultivated crop | 82    |
| wetland         | 90    |


Terms of use
============
This work is licensed under CC BY 4.0. To view a copy of this license, visit
https://creativecommons.org/licenses/by/4.0/


Citation
========
Allred, B.W., S.E. McCord, and S.L. Morford. 2024. Canopy height model and NAIP
imagery pairs across CONUS. bioRxiv 2024.12.24.630202 doi:
10.1101/2024.12.24.630202


Contacts
========
Brady Allred allredbw@gmail.com