import { createApp } from './src/app.ts';

const app = createApp({ serveStatic: true });

const port = Number(process.env.PORT) || 3000;
app.listen(port, '0.0.0.0', () => {
  console.log(`Robotica server listening on http://0.0.0.0:${port}`);
});
