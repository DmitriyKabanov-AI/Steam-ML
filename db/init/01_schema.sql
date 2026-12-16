CREATE DATABASE IF NOT EXISTS raw;
CREATE DATABASE IF NOT EXISTS core;
CREATE DATABASE IF NOT EXISTS marts;
CREATE TABLE IF NOT EXISTS raw.reviews (app_id UInt64, review_id String, created DateTime, positive String) ENGINE=MergeTree ORDER BY (app_id,created,review_id);
CREATE TABLE IF NOT EXISTS core.games (app_id UInt64, name String, release_date Date, genres String, developers String, rating Nullable(Float64), hit UInt8, n_reviews UInt64) ENGINE=MergeTree ORDER BY (release_date,app_id);
CREATE TABLE IF NOT EXISTS marts.embeddings (app_id UInt64, name String, genres String, release_date Date, embedding Array(Float32)) ENGINE=MergeTree ORDER BY app_id;
CREATE VIEW IF NOT EXISTS marts.genre_year AS SELECT toYear(release_date) AS year, arrayJoin(splitByChar(',',genres)) AS genre, count() AS releases, avg(rating) AS rating FROM core.games GROUP BY year,genre;
CREATE VIEW IF NOT EXISTS marts.developers AS SELECT arrayJoin(splitByChar(',',developers)) AS developer,count() AS releases,avg(rating) AS rating FROM core.games GROUP BY developer;
CREATE VIEW IF NOT EXISTS marts.genre_saturation AS SELECT arrayJoin(splitByChar(',',genres)) AS genre,count() AS releases FROM core.games WHERE release_date >= (SELECT max(release_date) FROM core.games)-365 GROUP BY genre;
