# syntax=docker/dockerfile:1.7
FROM ghcr.io/mlflow/mlflow:v3.19.0@sha256:a4d5f76fe30e96644497b5d9ec8956364b73f4a5e6164806df1536926437a056 AS mlflow

RUN pip install --no-cache-dir psycopg2-binary==2.9.10
