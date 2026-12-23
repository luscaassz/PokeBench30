"""Install an opt-in seed bridge on the pinned local Showdown checkout."""
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHOWDOWN = ROOT.parent / 'pokemon-showdown'
TARGET = SHOWDOWN / 'server' / 'room-battle.ts'
COMMIT = 'a5df8274e85b0889bf2a9b3422a08b39732374fc'
MARKER = 'POKEBENCH_SEED_BRIDGE_V1'

HELPER = r'''
// POKEBENCH_SEED_BRIDGE_V1: local, opt-in, single-use scenario files.
type PokeBenchTicket = {
    id: string;
    directory: string;
    request: any;
};

function takePokeBenchTicket(options: RoomBattleOptions): PokeBenchTicket | null {
    const directory = process.env.POKEBENCH_BRIDGE_DIR;
    if (!directory || options.players.length !== 2 || options.inputLog ||
        options.delayedStart || options.rated || options.tour ||
        !/^gen[1-9]randombattle$/.test(options.format)) return null;
    const ids = options.players.map(p => p?.user?.id);
    if (ids.some(id => !id || !/^[a-z0-9]{1,18}$/.test(id)) || ids[0] === ids[1]) return null;
    const pair = [...ids].sort().join('_');
    const pending = pbPath.join(directory, `pending_${pair}.json`);
    if (!pbFs.existsSync(pending)) return null;
    const request = JSON.parse(pbFs.readFileSync(pending, 'utf8'));
    if (!/^[a-f0-9]{32}$/.test(request.ticket_id) || request.format !== options.format ||
        !request.team_seeds || Object.keys(request.team_seeds).sort().join('_') !== pair) {
        throw new Error('PokeBench: invalid scenario ticket or player pair');
    }
    const seedPattern = /^sodium,[a-f0-9]{32}$/;
    if (!seedPattern.test(request.battle_seed) ||
        ids.some(id => !seedPattern.test(request.team_seeds[id]))) {
        throw new Error('PokeBench: invalid seed');
    }
    if (options.players.some(p => p.team)) {
        throw new Error('PokeBench: expected generated teams, not supplied teams');
    }
    // Consume once, before any simulator commands are sent.
    const claimed = pbPath.join(directory, `claimed_${request.ticket_id}.json`);
    if (pbFs.existsSync(claimed)) throw new Error('PokeBench: repeated ticket');
    pbFs.renameSync(pending, claimed);
    options.seed = request.battle_seed as PRNGSeed;
    for (const p of options.players) {
        p.seed = request.team_seeds[p.user.id] as PRNGSeed;
    }
    return {id: request.ticket_id, directory, request};
}

'''
AUDIT = '''
\t\t\tif (this.pokeBenchTicket) {
\t\t\t\tconst ticket = this.pokeBenchTicket;
\t\t\t\tconst destination = pbPath.join(ticket.directory, `audit_${ticket.id}.json`);
\t\t\t\tconst temporary = destination + '.tmp';
\t\t\t\tpbFs.writeFileSync(temporary, JSON.stringify({
\t\t\t\t\trequest: ticket.request, roomid: this.roomid,
\t\t\t\t\tendType: this.endType, data: this.logData,
\t\t\t\t\troomLog: this.room.getLog(-1),
\t\t\t\t}));
\t\t\t\tpbFs.renameSync(temporary, destination);
\t\t\t}
'''

def patch(source):
    changes = [
        ('import { execSync } from "child_process";', 'import { execSync } from "child_process";\nimport * as pbFs from "node:fs";\nimport * as pbPath from "node:path";'),
        ("\t/** should be '' for random teams */\n\tteam?: string;", "\t/** should be '' for random teams */\n\tteam?: string;\n\tseed?: PRNGSeed;"),
        ('export class RoomBattle extends RoomGame<RoomBattlePlayer> {', HELPER + 'export class RoomBattle extends RoomGame<RoomBattlePlayer> {\n\tprivate pokeBenchTicket: PokeBenchTicket | null = null;'),
        ('\t\tconst battleOptions = {', '\t\tthis.pokeBenchTicket = takePokeBenchTicket(options);\n\t\tconst battleOptions = {'),
        ('\t\t\t\tteam: playerOpts.team || undefined,', '\t\t\t\tteam: playerOpts.team || undefined,\n\t\t\t\tseed: playerOpts.seed,'),
        ('\t\t\tthis.logData = JSON.parse(lines[1]);', '\t\t\tthis.logData = JSON.parse(lines[1]);' + AUDIT.rstrip()),
    ]
    for old, new in changes:
        if source.count(old) != 1:
            raise RuntimeError(f'Expected exactly one anchor: {old!r}')
        source = source.replace(old, new, 1)
    return source

def main():
    head = subprocess.check_output(['git','rev-parse','HEAD'], cwd=SHOWDOWN, text=True).strip()
    if head != COMMIT:
        raise RuntimeError(f'Unexpected Showdown commit: {head}')
    original = TARGET.read_bytes()
    source = original.decode('utf-8').replace('\r\n','\n')
    if MARKER in source:
        print('Seed Bridge already installed; no files modified.')
        return
    dirty = subprocess.check_output(['git','status','--porcelain','--','server/room-battle.ts'], cwd=SHOWDOWN, text=True).strip()
    if dirty:
        raise RuntimeError('room-battle.ts has local changes; refusing to overwrite.')
    patched = patch(source)
    backup = ROOT / 'archive' / 'seed_bridge_v1' / 'room-battle.original.ts'
    backup.parent.mkdir(parents=True, exist_ok=True)
    if backup.exists() and backup.read_bytes() != original:
        raise RuntimeError('Existing backup differs; refusing to overwrite.')
    backup.write_bytes(original)
    if b'\r\n' in original:
        patched = patched.replace('\n','\r\n')
    TARGET.write_bytes(patched.encode('utf-8'))
    print('Seed Bridge V1 installed:', TARGET)
    print('Original SHA256:', hashlib.sha256(original).hexdigest())
    print('Patched SHA256:', hashlib.sha256(TARGET.read_bytes()).hexdigest())
    print('Backup:', backup)
    print('Review: git diff -- server/room-battle.ts')

if __name__ == '__main__':
    main()
