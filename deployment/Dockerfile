# Use a pre-built BentoML base image
FROM bentoml/bento-server:latest

# Set a working directory inside the container
WORKDIR /bento

# Copy the built Bento from your local environment into the container
# This assumes you have already run `bentoml build`
# You would copy the entire Bento directory into the container
# This is a conceptual step; `bentoml containerize` handles this automatically.
# For a manual Dockerfile, you would copy the built Bento.
# For `docker-compose`, you use the pre-built image tag.

# Set environment variables for better performance
ENV OMP_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV VECLIB_MAXIMUM_THREADS=1
ENV NUMEXPR_NUM_THREADS=1

# Expose the port the service will run on
EXPOSE 3000

# Update the health check to a POST request
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -X POST -f http://localhost:3000/health -H "Content-Type: application/json" -d "{}" || exit 1

# Define the command to run the service
# This command runs the service from the built Bento directory
CMD ["bentoml", "serve", "/bento"]