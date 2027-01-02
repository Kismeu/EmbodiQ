/* Supply same-origin byte ranges for the small demo MP4s on static hosts. */
const videoRoot = new URL('./videos/', self.registration.scope).href;
self.addEventListener('activate', event => event.waitUntil(self.clients.claim()));
self.addEventListener('fetch', event => {
  const req = event.request;
  if (!req.url.startsWith(videoRoot) || !req.url.endsWith('.mp4')) return;
  const range = /^bytes=(\d+)-(\d*)$/.exec(req.headers.get('Range'));
  if (!range) return;
  event.respondWith(fetch(req).then(async response => {
    if (response.status !== 200) return response;
    const video = await response.blob();
    const start = +range[1], end = range[2] ? Math.min(+range[2]+1,video.size) : video.size;
    if (start >= end) return new Response(null, {status:416});
    return new Response(video.slice(start,end), {status:206, headers:{
      'Content-Type':'video/mp4', 'Accept-Ranges':'bytes', 'Content-Length':end-start,
      'Content-Range':`bytes ${start}-${end-1}/${video.size}`
    }});
  }));
});
