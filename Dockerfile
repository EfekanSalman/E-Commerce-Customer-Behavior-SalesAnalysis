FROM ubuntu:latest
LABEL authors="efekan"

ENTRYPOINT ["top", "-b"]