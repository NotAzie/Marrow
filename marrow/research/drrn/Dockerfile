FROM eclipse-temurin:17-jre-jammy@sha256:fd8fcfc0a08450cb9989b780d5c2d4e62d10d94bb7a0624e41d5431dc09fbaf9 AS java

FROM python:3.8-slim@sha256:1d52838af602b4b5a831beb13a0e4d073280665ea7be7f69ce2382f29c5a613f

COPY --from=java /opt/java/openjdk /opt/java/openjdk

ENV JAVA_HOME=/opt/java/openjdk
ENV PATH="${JAVA_HOME}/bin:${PATH}"

WORKDIR /opt/drrn
COPY requirements.lock /tmp/requirements.lock

RUN python -m pip install --no-cache-dir --require-hashes \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r /tmp/requirements.lock

COPY runtime_preflight.py drrn_compat.py test_drrn_compat.py evaluation_variations.json /opt/drrn/

RUN python -m py_compile /opt/drrn/runtime_preflight.py /opt/drrn/drrn_compat.py \
    && python -m unittest -v test_drrn_compat

CMD ["python", "runtime_preflight.py"]
