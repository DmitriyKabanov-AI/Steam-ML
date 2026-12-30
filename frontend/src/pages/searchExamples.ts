import type { Game } from '../api';
import { matchesReleaseDate, type ReleaseDateRange } from '../components/YearPicker';
import { splitValues } from '../components/metadata';

export const EXAMPLE_COUNT = 6;
export const DESCRIPTION_EXAMPLE_COUNT = 3;
const STORAGE_KEY = 'steam-radar.search-description-history.v1';

type Theme = readonly [readonly string[], readonly string[], readonly string[]];

/** Combinatorial, but each theme has compatible settings, mechanics and goals. */
const themes: readonly Theme[] = [
  [
    ['A cozy farming sim in a seaside village', 'A peaceful life sim in a mountain valley', 'A gardening adventure on a small island', 'A rural management sim with changing seasons'],
    ['Grow rare crops and care for animals', 'Fish, forage and cook with local ingredients', 'Expand your garden and befriend the villagers', 'Explore the countryside and craft useful tools'],
    ['restore a family farm', 'revitalize the local community', 'prepare for the harvest festival', 'build a self-sustaining homestead'],
  ],
  [
    ['An open-world survival adventure in a frozen wilderness', 'A wilderness sandbox on a remote island', 'A cooperative survival game in a dense rainforest', 'A post-apocalyptic exploration game in ruined settlements'],
    ['Gather resources and construct shelters', 'Hunt for supplies and craft equipment', 'Explore caves and map safe routes', 'Build a camp and manage food and weather'],
    ['survive changing environmental hazards', 'establish a lasting settlement', 'reach unexplored regions', 'overcome increasingly difficult expeditions'],
  ],
  [
    ['A turn-based tactical RPG in a fantasy kingdom', 'A squad strategy game on a frontier colony', 'A tactical campaign across medieval borderlands', 'A sci-fi strategy game on an isolated planet'],
    ['Recruit specialists and plan coordinated attacks', 'Use cover and terrain to outmaneuver enemies', 'Upgrade equipment and manage scarce supplies', 'Complete branching missions with a customizable squad'],
    ['defend vulnerable settlements', 'secure strategic territory', 'lead your team through a dynamic campaign', 'overcome stronger opposing forces'],
  ],
  [
    ['A roguelike deckbuilder in a mysterious tower', 'A card-based adventure across enchanted ruins', 'A strategic card battler in a clockwork world', 'A dungeon-crawling roguelite with branching routes'],
    ['Collect cards and combine powerful effects', 'Build a deck around unique character abilities', 'Balance defensive cards and risky combinations', 'Discover relics and adapt your strategy each run'],
    ['defeat increasingly challenging bosses', 'find a path through ever-changing encounters', 'unlock new playstyles', 'complete a difficult campaign with a unique build'],
  ],
  [
    ['A fast-paced platform adventure in an underground city', 'A pixel-art action game on a floating archipelago', 'A metroidvania in a mechanical labyrinth', 'A side-scrolling adventure through forgotten temples'],
    ['Master precise jumps and discover hidden paths', 'Unlock traversal abilities and explore interconnected levels', 'Learn enemy patterns and upgrade combat skills', 'Solve environmental puzzles and collect upgrades'],
    ['reach previously inaccessible areas', 'uncover the history of the world', 'complete demanding boss encounters', 'find secret routes through the map'],
  ],
  [
    ['A city-building strategy game on a coastal plain', 'An infrastructure management sim in a mountain region', 'A settlement builder on an arid planet', 'An urban simulation spanning several climate zones'],
    ['Design transport networks and balance municipal budgets', 'Manage power, water and housing across districts', 'Organize supply chains and expand public services', 'Plan production while responding to population growth'],
    ['create a thriving sustainable city', 'solve traffic and resource shortages', 'support an expanding population', 'withstand environmental and economic challenges'],
  ],
  [
    ['A space exploration game in a distant star system', 'A space trading sim along a galactic frontier', 'A starship management adventure in uncharted space', 'A sci-fi sandbox across procedurally generated worlds'],
    ['Upgrade your ship and chart new routes', 'Trade cargo and negotiate with orbital settlements', 'Explore derelict vessels and recover rare materials', 'Recruit a crew and manage fuel and equipment'],
    ['establish a successful interstellar expedition', 'discover unusual planetary systems', 'build a reputation among spacefaring factions', 'survive long journeys between distant stations'],
  ],
  [
    ['A narrative detective game in a quiet mountain town', 'A mystery adventure set in a coastal hotel', 'An investigative story in a forgotten railway station', 'A dialogue-driven thriller in a historical city'],
    ['Interview witnesses and compare conflicting testimony', 'Inspect locations and assemble evidence', 'Solve puzzles and follow branching conversations', 'Reconstruct past events through documents and clues'],
    ['uncover the truth behind a disappearance', 'solve a case with multiple possible outcomes', 'reveal long-hidden community secrets', 'make choices that shape the investigation'],
  ],
  [
    ['A realistic driving game on winding mountain roads', 'An arcade racing game across colorful city circuits', 'An off-road rally game in remote landscapes', 'A precision motorsport sim on technical tracks'],
    ['Tune vehicles and practice challenging corners', 'Master braking and compete in timed stages', 'Upgrade handling and adapt to changing road conditions', 'Improve racing lines and unlock new vehicles'],
    ['win a season of races', 'beat personal time records', 'complete challenging events', 'progress through increasingly demanding competitions'],
  ],
  [
    ['A cooperative puzzle adventure in an abandoned laboratory', 'A first-person puzzle game in a surreal museum', 'A logic adventure through mysterious floating rooms', 'A physics puzzle game in an automated research facility'],
    ['Manipulate objects and coordinate switches', 'Solve spatial challenges with unusual tools', 'Experiment with mechanisms and changing environments', 'Combine clues and plan multi-step solutions'],
    ['unlock the route to the next chamber', 'discover the purpose of the facility', 'complete increasingly complex puzzles', 'escape a series of connected rooms'],
  ],
  [
    ['A rhythm action game in a vibrant futuristic city', 'A music-driven arcade game with abstract visuals', 'A rhythm platformer through shifting geometric landscapes', 'A music challenge game with colorful stage environments'],
    ['Match precise inputs to rhythmic patterns', 'Build combos through increasingly complex sequences', 'Practice difficult patterns and refine timing', 'Navigate obstacles synchronized with the soundtrack'],
    ['master demanding levels', 'improve your high scores', 'unlock new challenge modes', 'complete a series of fast-paced stages'],
  ],
  [
    ['A factory automation game on an alien moon', 'A logistics sandbox in a remote industrial valley', 'An engineering simulation in a modular research base', 'A production management game in a sprawling workshop'],
    ['Design conveyor systems and route materials', 'Automate manufacturing with customizable machinery', 'Balance energy demand and resource extraction', 'Optimize transport links and production bottlenecks'],
    ['build an efficient automated network', 'complete ambitious engineering projects', 'scale production without exhausting resources', 'deliver increasingly complex manufactured goods'],
  ],
  [
    ['A cooperative cooking game in a bustling food market', 'A restaurant management adventure in a small town', 'A culinary simulation on a traveling food truck', 'A kitchen strategy game in a seaside cafe'],
    ['Prepare dishes and coordinate kitchen stations', 'Source ingredients and design seasonal menus', 'Manage orders and improve cooking equipment', 'Balance preparation times and customer preferences'],
    ['serve demanding guests efficiently', 'grow a successful local restaurant', 'complete a series of culinary challenges', 'earn a reputation for creative dishes'],
  ],
  [
    ['A stealth action adventure in a fictional fortified city', 'A tactical infiltration game in a futuristic research complex', 'A stealth puzzle game across interconnected facilities', 'A spy adventure in a fictional coastal metropolis'],
    ['Observe patrol patterns and plan quiet routes', 'Use disguises and gadgets to avoid detection', 'Explore alternate passages and solve security puzzles', 'Complete missions with limited resources and tools'],
    ['retrieve hidden information', 'reach secure objectives undetected', 'unlock new mission approaches', 'finish a branching fictional espionage campaign'],
  ],
  [
    ['A sports management game for a growing club', 'A team sports simulation with a seasonal campaign', 'A competitive sports strategy game in fictional leagues', 'A coaching simulation focused on player development'],
    ['Scout new players and develop team tactics', 'Plan training sessions and manage team morale', 'Analyze match statistics and adjust lineups', 'Balance player contracts and coaching resources'],
    ['build a successful long-term team', 'compete for promotion across divisions', 'win a challenging championship', 'develop promising young talent'],
  ],
  [
    ['A relaxing exploration game across hand-painted islands', 'A wildlife photography adventure in a vast national park', 'A nature conservation sim in a coastal ecosystem', 'A peaceful discovery game in a sprawling botanical reserve'],
    ['Photograph wildlife and document rare species', 'Explore trails and record environmental changes', 'Collect field notes and restore habitats', 'Navigate diverse landscapes and follow animal activity'],
    ['complete a wildlife research journal', 'protect fragile natural habitats', 'discover hidden areas of the reserve', 'learn about interconnected ecosystems'],
  ],
];

function themeDescriptions([settings, mechanics, goals]: Theme): string[] {
  return settings.flatMap(setting => mechanics.flatMap(mechanic =>
    goals.map(goal => `${setting}. ${mechanic} to ${goal}.`),
  ));
}

export function descriptionPool(): string[] {
  return [...new Set(themes.flatMap(themeDescriptions))];
}

export function readDescriptionHistory(): Set<string> {
  try {
    const saved: unknown = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || '[]');
    return new Set(Array.isArray(saved) ? saved.filter((value): value is string => typeof value === 'string') : []);
  } catch {
    return new Set();
  }
}

export function rememberDescriptions(batch: readonly string[]): void {
  if (!batch.length) return;
  try {
    const seen = readDescriptionHistory();
    batch.forEach(value => seen.add(value));
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify([...seen]));
  } catch {
    // In private/restricted storage the in-memory deck still prevents repeats.
  }
}

function shuffle<T>(values: T[], random: () => number): T[] {
  for (let i = values.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [values[i], values[j]] = [values[j], values[i]];
  }
  return values;
}

/** Random order without replacement; prefer three different themes per batch. */
export function createDescriptionDeck(seen: ReadonlySet<string> = readDescriptionHistory(), random = Math.random): string[] {
  const unique = new Set(seen);
  const pools = themes.map(theme => shuffle(themeDescriptions(theme).filter(value => {
    if (unique.has(value)) return false;
    unique.add(value);
    return true;
  }),random));
  const deck: string[] = [];
  let active = pools.filter(pool => pool.length);
  while (active.length) {
    // At most one description from each theme in a batch as long as possible.
    const distinct = shuffle([...active],random).slice(0,DESCRIPTION_EXAMPLE_COUNT);
    for (const pool of distinct) deck.push(pool.pop()!);
    // If fewer themes remain, fill the last slots of the batch from them.
    while (deck.length % DESCRIPTION_EXAMPLE_COUNT !== 0) {
      const remaining = pools.filter(pool => pool.length);
      if (!remaining.length) break;
      deck.push(remaining[Math.floor(random()*remaining.length)].pop()!);
    }
    active = pools.filter(pool => pool.length);
  }
  return deck; // Never wrap around to a previously shown query.
}

export function titleExampleRequest(range: ReleaseDateRange | null, genres: readonly string[], seed: number): string {
  const params = new URLSearchParams({seed: String(seed), n: '10'});
  if (range) {
    params.set('from', range.from);
    params.set('to', range.to);
  }
  if (genres.length) params.set('genres', genres.join(','));
  return `/dashboard/search-examples?${params}`;
}

/** Apply the same predicates used by Search results, then the selected ordering. */
export function selectTitleExamples(
  games: readonly Game[],
  range: ReleaseDateRange | null,
  genres: readonly string[],
  sort: string,
  count = EXAMPLE_COUNT,
): string[] {
  const filtered = games.filter(game => {
    const title = game.name?.trim();
    return !!title && title.length >= 3 && title.length <= 4000 &&
      matchesReleaseDate(game.release_date, range) &&
      (!genres.length || (!!game.genres && genres.some(genre => splitValues(game.genres || '').includes(genre))));
  });
  const yearOf = (g: Game) => {
    const y = Number(g.release_date?.slice(0, 4));
    return Number.isInteger(y) && y > 0 ? y : undefined;
  };
  if (sort === 'name') filtered.sort((a,b) => (a.name || '').localeCompare(b.name || ''));
  if (sort === 'new' || sort === 'old') filtered.sort((a,b) => {
    const x = yearOf(a), y = yearOf(b);
    if (x === undefined) return y === undefined ? 0 : 1;
    if (y === undefined) return -1;
    return sort === 'new' ? y - x : x - y;
  });
  const seen = new Set<string>();
  const titles: string[] = [];
  for (const game of filtered) {
    const title = game.name!.trim();
    const key = title.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    titles.push(title);
    if (titles.length >= count) break;
  }
  return titles;
}
