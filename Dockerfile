FROM golang:1.27.5@sha256:69a66737734b5ce5a8fd0d5f4a6f2cfa052d4c5771d9617947b0603680551deb AS builder
WORKDIR /workspace
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 go build -a -o inferctl .

FROM gcr.io/distroless/static:nonroot
COPY --from=builder /workspace/inferctl /usr/local/bin/inferctl
USER 65532:65532
ENTRYPOINT ["inferctl"]
