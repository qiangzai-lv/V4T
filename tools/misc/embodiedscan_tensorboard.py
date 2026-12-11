"""Serve TensorBoard for a single experiment with validation PLY downloads.

python tools/misc/embodiedscan_tensorboard.py --logdir work_dirs/RUN --port 6006
"""
import sys
from html import escape
from pathlib import Path
from urllib.parse import urlencode

from tensorboard import default, program
from tensorboard.backend import http_util
from tensorboard.plugins import base_plugin
from werkzeug.utils import send_file
from werkzeug.wrappers import Request


class ValidationPLYPlugin(base_plugin.TBPlugin):
    plugin_name = 'v4t_ply'

    def __init__(self, context):
        self.root = Path(context.logdir).resolve()

    def is_active(self):
        return True

    def frontend_metadata(self):
        return base_plugin.FrontendMetadata(es_module_path='/index.js', tab_name='Validation PLY')

    def get_plugin_apps(self):
        return {'/index.js': self.script, '/index': self.index, '/download': self.download}

    def artifacts(self):
        # The hook publishes scene.json last, after both atomic PLY renames.
        files = {}
        for manifest in sorted(self.root.glob('*/val_previews/epoch_*/rank_*/scannet/scene*/scene.json')):
            scene_dir = manifest.parent
            epoch = scene_dir.parents[2].name
            for name in ('gt.ply', 'pred.ply', 'scene.json'):
                path = scene_dir / name
                if path.is_file() and path.resolve().is_relative_to(self.root):
                    files[epoch, scene_dir.name, name] = path
        return files

    @Request.application
    def index(self, request):
        rows = []
        files = self.artifacts()
        for epoch, scene in sorted({k[:2] for k in files}, key=lambda k: (-int(k[0][6:]), k[1])):
            links = []
            for name in ('gt.ply', 'pred.ply', 'scene.json'):
                query = urlencode(dict(epoch=epoch, scene=scene, file=name))
                links.append(f'<td><a href="download?{escape(query)}" download>{name}</a></td>')
            rows.append(f'<tr><td>{int(epoch[6:])}</td><td>{escape(scene)}</td>{"".join(links)}</tr>')
        table = ('<table cellpadding="7"><thead><tr><th>Epoch</th><th>ScanNet scene</th>'
                 '<th>Ground truth</th><th>Predictions</th><th>Box labels and scores</th>'
                 '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table>')
        content = table if rows else '<p>Waiting for the first validation outputs.</p>'
        html = ('<!doctype html><html><meta charset="utf-8"><title>Validation PLY</title>'
                f'<body><h2>{escape(self.root.name)}</h2>{content}</body></html>')
        return http_util.Respond(request, html, 'text/html')

    @Request.application
    def script(self, request):
        return http_util.Respond(request, """
export async function render() {
    const url = new URL('./index', import.meta.url);
    const response = await fetch(url, {cache: 'no-store'});
    const page = new DOMParser().parseFromString(await response.text(), 'text/html');
    for (const link of page.querySelectorAll('a')) {
        link.href = new URL(link.getAttribute('href'), url).href;
    }
    document.body.replaceChildren(...page.body.childNodes);
}
""", 'text/javascript')

    @Request.application
    def download(self, request):
        key = tuple(request.args.get(k, '') for k in ('epoch', 'scene', 'file'))
        path = self.artifacts().get(key)
        if path is None:
            return http_util.Respond(request, 'Unknown validation artifact', 'text/plain', code=404)
        response = send_file(path, request.environ, as_attachment=True,
                             download_name='_'.join(key), conditional=True)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response


if __name__ == '__main__':
    board = program.TensorBoard(plugins=[*default.get_static_plugins(), ValidationPLYPlugin])
    board.configure(argv=sys.argv)
    sys.exit(board.main())
