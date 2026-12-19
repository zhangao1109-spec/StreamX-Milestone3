# StreamX · Movie recommendations with NeuMF

**Deep Learning and Software Engineering · Milestone 3**

StreamX ranks movies for an existing MovieLens user with a trained Neural Matrix Factorization (NeuMF) model. The web interface shows the user's rating history, recommends unseen films, and lets visitors search the catalog and explore similar titles. The supplied checkpoint runs on CPU.

## Run with Docker

Install Docker Desktop with Linux containers or Docker Engine with Compose v2. Start Docker and open a terminal in the directory containing `docker-compose.yml`. On Windows, use the WSL 2 backend. No host Python installation or GPU is required.

The submission includes the MovieLens 1M data and trained checkpoint. Docker reads all three data files locally. The first build may need internet access for the Python base image and packages. After the build, the service runs offline.

```sh
docker compose up --build -d
docker compose ps
```

Wait for the service to become healthy. Open [StreamX](http://127.0.0.1:8000/) and check the [health endpoint](http://127.0.0.1:8000/api/health).

```json
{"status":"ok","model":"NeuMF","users":6040,"items":3706}
```

Run the checks from the same directory while the service is running.

```sh
docker compose exec -T streamx python -m tests.test_recommender
```

Expected final line with the supplied checkpoint is **30/30 checks passed**. The suite checks model loading, ranking, filtering, search, similarity, API responses, web assets and handling of unknown users.

| Task | Command |
| --- | --- |
| Read service logs | `docker compose logs --tail 60 streamx` |
| Stop the service and keep the container | `docker compose stop` |
| Restart the stopped container | `docker compose start` |
| Remove the project's container and network | `docker compose down` |
| Start again using the local image | `docker compose up -d` |

If port 8000 is occupied, set `$env:STREAMX_PORT="8001"` in PowerShell or `export STREAMX_PORT=8001` in Bash before running Compose. Use [port 8001](http://127.0.0.1:8001/) in the browser. The service still listens on port 8000 inside the container.

## Demo and cross-machine verification

Run the same Git commit on all three development-group laptops and all three laptops in the assigned group. Each person should build and run the service locally. Keep the tested container available for the live demo.

1. **Recommendations** — Set **User** to `1`, select **10** results and exclude seen titles. Click **Get recommendations**. Check the profile, history and ten ranked movies. The first title should be *Shawshank Redemption, The (1994)*. Try another user to confirm the ranking changes.
2. **Browse movies** — Search for `Matrix`, open *Matrix, The (1999)* and inspect the similar titles.
3. **Model & experiments** — Compare the four metrics with the table below and confirm that all eight figures load.
4. **Consistency** — Open the [reference request](http://127.0.0.1:8000/api/recommend?user_id=1&top_n=10) and compare the ordered `item_id` values against the sequence below. Record the OS, CPU architecture, commit, test count, UI result and any discrepancy for each laptop.

```text
318, 953, 899, 2081, 1196, 364, 593, 34, 1198, 1947
```

This sequence is specific to the supplied checkpoint and default filter. The automated test count alone does not establish that the six laptops have been checked.

## Repository guide

| Path | Purpose |
| --- | --- |
| [Dockerfile](Dockerfile) and [Compose configuration](docker-compose.yml) | Build the Python 3.11 CPU image, prepare data, run as an unprivileged user and publish the service on localhost. |
| [requirements.txt](requirements.txt) | Pin NumPy and PyTorch for inference and training. |
| [app/server.py](app/server.py) | Serve the browser interface, figures and JSON endpoints using Python's HTTP server. |
| [app/static/](app/static/) | HTML, CSS and JavaScript for the three tabs. |
| [src/config.py](src/config.py) | Paths, evaluation seeds, demographic labels and training defaults. |
| [data/](data/) | Local ratings, movie metadata and user records for training and serving. |
| [src/data.py](src/data.py) | Parse local files, split interactions and build evaluation candidates. |
| [src/model.py](src/model.py) and [src/train.py](src/train.py) | Define NeuMF, train with negative sampling and evaluate the selected checkpoint. |
| [src/recommender.py](src/recommender.py) | Rank movies, filter history, search titles and retrieve neighbors using learned item embeddings. |
| [artifacts/neumf_best.pt](artifacts/neumf_best.pt) | Trained weights, architecture, ID mappings and training information. |
| [artifacts/meta.json](artifacts/meta.json) | Saved run configuration, learning history, counts and evaluation metrics. |
| [docs/figures/](docs/figures/) | Eight Milestone 2 figures used by the experiments tab. |
| [tests/test_recommender.py](tests/test_recommender.py) | Model and HTTP integration checks. |

## Dataset and reproducibility

[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) contains 1,000,209 ratings from 6,040 users. The model covers the 3,706 movies that appear in the ratings. The catalog also contains titles without ratings.

The three tab-separated UTF-8 files are part of the submission. Keep their names and location unchanged.

| File | Records | Fields |
| --- | ---: | --- |
| [ml1m_ratings.dat](data/ml1m_ratings.dat) | 1,000,209 | User ID, movie ID, rating, timestamp |
| [ml1m_items.dat](data/ml1m_items.dat) | 3,883 | Movie ID, title, genres |
| [ml1m_users.dat](data/ml1m_users.dat) | 6,040 | User ID, gender, age group, occupation, ZIP code |

Docker copies these files into the image and builds `artifacts/cache.npz` locally. The cache stores the chronological splits, ID mappings and evaluation candidates. It can be regenerated from the included files. No dataset download is required for training or inference.

**Data use.** The [GroupLens terms for MovieLens 1M](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) require separate permission to redistribute the data. Obtain permission before distributing this repository or an image containing the data.

## Model and evaluation

NeuMF combines a 16-dimensional generalized matrix factorization branch with a multilayer perceptron using 64-dimensional embeddings and hidden layers of 64, 32, 16 and 8 units. The model uses sigmoid scores to rank candidates. These scores are relative ranking signals and should not be read as calibrated probabilities.

For each user, the latest interaction forms the test set and the previous interaction forms the validation set. Earlier interactions supply training data. Ratings of four stars or higher count as positives. For each eligible held-out positive, evaluation ranks it against 99 sampled unobserved movies using fixed seeds.

| Split | Evaluated users | HR@10 | NDCG@10 |
| --- | ---: | ---: | ---: |
| Validation | 3,486 | 0.7252 | 0.4425 |
| Test | 3,563 | 0.7191 | 0.4320 |

HR@10 measures how often the held-out movie reaches the top ten. NDCG@10 rewards placing it nearer the top. These sampled evaluation metrics differ from the live ranking over the full eligible catalog.

The supplied run used learning rate `0.0005`, batch size `256`, six negatives per positive and seed `104`. Validation NDCG@10 peaked at epoch 4. Training stopped at epoch 7 after three epochs without improvement.

### Optional retraining

Use a separate working copy with Python 3.11 and an activated virtual environment. Training writes both the checkpoint and metadata, replacing the supplied results in that copy.

```sh
python -m pip install -r requirements.txt
python -m src.train --device cpu
python -m tests.test_recommender --offline
```

The original training run used CUDA. A new run can produce different weights and metrics. Rebuild the image to serve a new checkpoint. The experiment figures describe the original study and are static.

## API examples

All routes use HTTP GET. The default base address is `http://127.0.0.1:8000`.

| Request | Response |
| --- | --- |
| `/api/health` | Model readiness and counts |
| `/api/overview` | Model information and metrics |
| `/api/recommend?user_id=1&top_n=10` | Profile and ranked recommendations |
| `/api/user/1/history` | Rating history |
| `/api/movies/search?q=Matrix` | Matching movies |
| `/api/movies/popular` | Popular movies |
| `/api/movie/318` | Details and similar titles |
| `/api/random-user` | A user for the demo |

The demo serves existing users and has no authentication. Keep the published port bound to localhost.

## References

- F. Maxwell Harper and Joseph A. Konstan (2015). [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). ACM Transactions on Interactive Intelligent Systems.
- Xiangnan He et al. (2017). [Neural Collaborative Filtering](https://doi.org/10.1145/3038912.3052569). Proceedings of the 26th International Conference on World Wide Web.
