# Data schema

All published tables use English filenames and English column names. Large tables are gzip-compressed CSV files and can be opened directly by pandas.

## Node tables

`data/source/node_features.csv.gz` and `data/external/node_features.csv.gz` contain one row per grid node.

| Column | Meaning |
| --- | --- |
| `ID` | Unique grid-node identifier |
| `Main_Landuse` | Dominant land-use class in English |
| `Elevation` | Grid elevation |
| `NDVI` | Normalized difference vegetation index |
| `P24P` | Multi-year mean annual maximum 24-hour precipitation, called P24max in the manuscript |
| `FP` | Mean annual frequency of heavy-precipitation days |
| `TPI` | Topographic position index |
| `Avg_Building_Height` | Average building height |
| `Pipe_Density` | Drainage-pipe density |

The feature order is fixed because the node encoder applies one-dimensional convolutions to the eight feature tokens.

## Source sample and split tables

Each source sample table contains only `ID` and hard binary `label`. Files are organized by outer spatial fold and paired repeat. Split tables assign every source node to `train`, `tune`, `test`, or `gap`.

The `gap` role enforces the 300 m exclusion buffer. Edges crossing partition boundaries or involving gap nodes are removed before message passing. Node and edge scaling statistics are fitted on the training partition only.

## Observed points and mapped positive grids

Both `data/source/evaluation/` and `data/external/evaluation/` contain the original point inventory and the corresponding positive-grid inventory.

`observed_points_to_grid.csv` contains one row per recorded waterlogging location:

| Column | Meaning |
| --- | --- |
| `point_id` | Study-area-local identifier of the original recorded point |
| `grid_id` | Identifier of the grid containing that point |
| `x` | Supplied projected x coordinate of the original point, in metres |
| `y` | Supplied projected y coordinate of the original point, in metres |

`mapped_positive_grids.csv.gz` contains every grid labelled positive by the 125 m point-to-grid mapping:

| Column | Meaning |
| --- | --- |
| `grid_id` | Positive grid identifier |
| `grid_x` | Projected x coordinate of the grid centroid, in metres |
| `grid_y` | Projected y coordinate of the grid centroid, in metres |
| `nearest_point_id` | Identifier of the nearest original recorded point |
| `distance_to_nearest_point_m` | Euclidean point-to-centroid distance in metres; always no greater than 125 m |

The source inventory contains 141 original points and 3,942 mapped positive grids. The independent Tongzhou inventory contains 13 original points and 3,108 mapped positive grids. If positive buffers overlap, `nearest_point_id` provides a single deterministic provenance assignment; the grid remains one binary-positive observation.

## External evaluation tables

Each `samples_draw_<n>.csv.gz` table contains `ID` and hard binary `label` for one balanced external evaluation draw. These labels are never passed to preprocessing, model construction, checkpoint selection, threshold selection, or inference.

The Tongzhou point and positive-grid mappings are retained for transparent evaluation provenance. Local matched backgrounds are generated during evaluation according to the manuscript: five same-land-use grids 300-500 m from each location, more than 150 m from every recorded location, ranked by standardized environmental-feature distance.

## Relation tables

All relation tables contain source and target IDs followed by physical edge attributes.

- `surface_edges.csv.gz`: directed overland-flow topology, terrain, distance, roughness, road, imperviousness, green-space, and vegetation attributes.
- `drainage_edges.csv.gz`: directed pipe-network topology and conveyance-related attributes.
- `river_edges.csv.gz`: directed river-routing and outfall-exchange topology with channel and conveyance attributes.
- `adjacency_edges.csv.gz`: shared-boundary topology with boundary length and type. The loader expands each physical adjacency edge in both message-passing directions.

Continuous node and edge attributes are median-imputed where applicable and robustly scaled using the training median and interquartile range. Binary edge indicators retain their original values.
