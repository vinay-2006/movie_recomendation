# CineMatch frontend

The React and TypeScript client for CineMatch. It provides the catalog, personalized recommendations, Taste Mixer, onboarding, rating history, and model metrics views.

## Local development

Start the FastAPI service and prepare the trained models using the [project quickstart](../README.md#run-locally). Then, from this directory:

```bash
npm ci
npm run dev -- --host 127.0.0.1 --port 5174
```

Open [localhost:5174](http://127.0.0.1:5174). The client expects the local API on port 8008 for this setup; see [the API client](src/api/client.ts).

Use `npm run build` to type-check and build the app, and `npm run lint` to run Oxlint.
