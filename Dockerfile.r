# R image for the psychometrics helpers.
#
# Built from the Phase 1b R image (R 4.2.2 + lavaan + jsonlite) and adds the
# two packages the certified helpers need but that image lacked: mirt (IRT)
# and CDM (cognitive diagnosis). Versions are pinned; the manifest written
# after the build is r_versions.json, which the Writer reads instead of
# guessing a version string.
FROM edm-ars-sandbox:r

USER root

RUN apt-get update && \
    apt-get install -y --no-install-recommends cmake gfortran libblas-dev liblapack-dev libgfortran5 && \
    rm -rf /var/lib/apt/lists/*

RUN R -e "install.packages('remotes', repos='https://cloud.r-project.org')"

# mgcv is a recommended package the slim R image omits; mirt -> vegan needs it.
# The current CRAN mgcv requires R >= 4.4, so pin the last release that builds
# on the image's R 4.2.2, and pin vegan/Deriv for the same reason.
RUN R -e "remotes::install_version('mgcv', version='1.8-42', repos='https://cloud.r-project.org', upgrade='never')" && \
    R -e "remotes::install_version('vegan', version='2.6-4', repos='https://cloud.r-project.org', upgrade='never')" && \
    R -e "remotes::install_version('Deriv', version='4.1.3', repos='https://cloud.r-project.org', upgrade='never')"

# Pinned to versions that build on R 4.2.2. install_version() reads the CRAN
# archive, so a later CRAN release cannot silently change the analysis
# environment between runs.
RUN R -e "remotes::install_version('lavaan', version='0.6.14', repos='https://cloud.r-project.org', upgrade='never')" && \
    R -e "remotes::install_version('mirt', version='1.40', repos='https://cloud.r-project.org', upgrade='never')" && \
    R -e "remotes::install_version('CDM', version='8.2-6', repos='https://cloud.r-project.org', upgrade='never')"

RUN Rscript -e "library(lavaan); library(mirt); library(CDM); cat('R packages OK\n')"

WORKDIR /workspace
