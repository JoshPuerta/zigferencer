//! Golden-id gate for the inkling2 pre-tokenizer and the inkling chat wrap against the real
//! Inkling-2-Mini GGUF.
//!
//! Reference. The expected ids come from `llama-tokenize --ids` of the reference tokenizer, with
//! the vocab of the same file. The texts are ASCII, the scope in which the splitter is exact.
//!
//! Prompts. The five raw prompts are a short sentence, code, JSON, a long passage, and a
//! mix of case changes, digit runs, CRLF, and contractions. The split cases cover each alternative
//! of the regex.
//!
//! Scope. No merge of this vocab crosses a case change, an apostrophe, or a slash after a CR or LF.
//! So the llama3 split gives these ids too. These ids do not pin the case split. The split table
//! of `bpe.zig` pins the regex.
//!
//! Chat. The wrapped prompts equal a hand render of the template of the file. They hold control
//! tokens, so the reference parses specials.
//!
//! Fixture. The test reads the file from the models directory. Without the directory or the file
//! it skips, because the file is not in the registry.

const std = @import("std");
const zigferencer = @import("zigferencer");
const parser = zigferencer.parser;
const vocab_mod = zigferencer.vocab;
const bpe = zigferencer.bpe;
const chat = zigferencer.chat;

// -- fixtures ---------------------------------------------------------------

const model_dir = "AtomicChat_Inkling-2-Mini-Uncensored-GGUF";
const model_file = "Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf";

const Case = struct { text: []const u8, ids: []const u32 };
const p1_text = "The capital of France is";
const p1_ids = [_]u32{
    371, 151451, 149879, 151194, 149884,
};
const p2_text = "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    " ++
    "a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a" ++
    "\n\n# Print the first ten numbers.\nfor i in range(10):\n    print(i, fibo" ++
    "nacci(i))\n";
const p2_ids = [_]u32{
    1719,   220,    46389,  7,      77,     8,      25,     198,    149862, 172706,
    72358,  149876, 149934, 12,     258,    181713, 150107, 13,     70646,  198,
    149862, 149878, 11,     149963, 196977, 220,    15,     11,     220,    16,
    198,    149862, 149887, 197001, 149881, 150354, 7,      77,     8,      25,
    198,    149860, 149862, 149878, 11,     149963, 196977, 149963, 11,     149878,
    196986, 149963, 198,    149862, 150583, 149878, 68014,  2,      158070, 149876,
    150135, 150482, 150920, 13,     198,    307,    149900, 149881, 150354, 7,
    68026,  8,      25,     198,    149862, 151984, 7,      72,     11,     220,
    46389,  7,      72,     8,      8,      198,
};
const p3_text = "{\"name\": \"Ada Lovelace\", \"born\": 1815, \"fields\": [\"mathematics\"," ++
    " \"computing\"], \"notes\": {\"engine\": \"Analytical\", \"program\": true" ++
    ", \"pages\": [3, 14, 159]}, \"id\": \"AL-1815/12/10\"}\nWrite the same rec" ++
    "ord as YAML:\n";
const p3_ids = [_]u32{
    90,     1,     930,    1,      25,     196980, 51706,  151047, 1147,   794,
    1,      11,    196980, 3692,   1,      25,     220,    72892,  20,     11,
    196980, 73240, 1,      25,     196989, 1,      80321,  1,      11,     196980,
    94516,  1,     60,     11,     196980, 78402,  1,      25,     196983, 1,
    4718,   1,     25,     196980, 3344,   63951,  1,      11,     196980, 2629,
    1,      25,    150302, 11,     196980, 73963,  1,      25,     196989, 18,
    11,     220,   68084,  11,     220,    74796,  60,     92,     11,     196980,
    313,    1,     25,     196980, 145873, 12,     72892,  20,     14,     68040,
    14,     68026, 1,      92,     198,    3711,   149876, 150244, 151481, 149891,
    199196, 25,    198,
};
const p4_text = "The history of the lighthouse is a history of trade, weather, and stubborn" ++
    " engineering. Long before electric lamps, sailors relied on fires lit on h" ++
    "illtops and towers to mark dangerous coasts. The Pharos of Alexandria, fin" ++
    "ished around 280 BC, stood for centuries as the tallest building made by h" ++
    "uman hands, and its name became the word for lighthouse in several languag" ++
    "es. Its light came from a fire, and some accounts say a polished mirror th" ++
    "rew the glow far out to sea.\n\nIn the centuries that followed, most coast" ++
    "al lights were simple. A keeper burned wood, coal, or candles, and the lig" ++
    "ht was weak and smoky. Glass windows clouded with soot, and in bad storms " ++
    "the fire went out altogether. Ships still wrecked on rocks that were marke" ++
    "d, because a dim light at night is easy to confuse with a cottage window o" ++
    "r a star near the horizon.\n\nThe great change came in the early nineteent" ++
    "h century. Augustin Fresnel, a French engineer, designed a lens built from" ++
    " rings of glass prisms. Each ring bent the light a little more than the on" ++
    "e inside it, so the whole lens gathered almost all of the light from a sin" ++
    "gle flame and send it out in a narrow, bright beam. A Fresnel lens was lig" ++
    "hter and thinner than a solid lens of the same power, and it was made in s" ++
    "ections and carried to remote towers. By the 1860s, many nations had adopt" ++
    "ed the design, and the range of a good light grew from a few miles to more" ++
    " than twenty.\n\nLighthouses also learned to speak in patterns. If every t" ++
    "ower showed a steady light, a captain was not able to tell one from anothe" ++
    "r. So each light received a character: a sequence of flashes, eclipses, an" ++
    "d colors. One tower flashed white every ten seconds, another showed two re" ++
    "d flashes and then a long dark gap. Printed lists of lights gave the chara" ++
    "cter of each tower, and a navigator who counted the seconds found his posi" ++
    "tion even on a moonless night.\n\nKeeping a lighthouse was hard and lonely" ++
    " work. Keepers trimmed wicks, polished brass, wound the clockwork that tur" ++
    "ned the lens, and wrote the weather in a log every few hours. On rock towe" ++
    "rs far from land, they spent weeks without seeing a boat. Families sometim" ++
    "es lived at the station, and children learned to row, to read signals, and" ++
    " to watch the sea for trouble. Many keepers rescued sailors from wrecks, r" ++
    "owing out into waves that larger boats refused to face.\n\nDuring the twen" ++
    "tieth century, electricity, radio beacons, and later satellite navigation " ++
    "changed the job again. Automatic lamps replaced the flame, and timers repl" ++
    "aced the keeper. Most towers today run without anyone living in them, and " ++
    "some have become museums, hotels, or simple landmarks. Yet the old lights " ++
    "still matter. Satellites can fail, batteries can die, and a bright flash o" ++
    "n a dark coast is a message that any sailor can read without a screen.\n";
const p4_ids = [_]u32{
    371,    151698, 149879, 149876, 186077, 133997, 149884, 149878, 151698, 149879,
    154449, 11,     154046, 11,     149880, 220,    45171,  156464, 13,     153666,
    150463, 155092, 169167, 82,     11,     180570, 34921,  158628, 302,    149894,
    152468, 82,     152255, 149894, 175343, 1531,   82,     149880, 170850, 82,
    149882, 152070, 154965, 165000, 82,     13,     149917, 220,    54169,  2122,
    149879, 160658, 118646, 11,     163535, 150829, 220,    76237,  198365, 11,
    170370, 149887, 187372, 149891, 149876, 150666, 38392,  152668, 150487, 149910,
    150751, 155472, 11,     149880, 150114, 150231, 155014, 149876, 151290, 149887,
    186077, 133997, 149881, 151407, 159519, 13,     159394, 150932, 152833, 149920,
    149878, 152468, 11,     149880, 150136, 160324, 150657, 149878, 191769, 302,
    163697, 220,    33967,  149876, 192556, 150774, 150063, 149882, 151333, 13,
    68014,  368,    149876, 187372, 149890, 154511, 11,     150230, 188010, 178194,
    150030, 150744, 13,     149897, 220,    118570, 159100, 302,    158000, 11,
    162263, 11,     149918, 166738, 2567,   11,     149880, 149876, 150932, 149933,
    153233, 149880, 156262, 3834,   13,     186030, 160554, 151731, 275,    32426,
    149899, 220,    48634,  11,     149880, 149881, 151852, 168566, 82,     149876,
    152468, 153397, 150063, 153329, 2417,   13,     152940, 33983,  150750, 220,
    37519,  302,    149894, 182688, 149890, 150030, 159344, 11,     150301, 149878,
    152160, 150932, 149922, 153419, 149884, 151851, 149882, 149911, 4378,   149899,
    149878, 220,    127364, 152518, 149918, 149878, 151704, 152836, 149876, 161649,
    13,     68014,  371,    151544, 150457, 152833, 149881, 149876, 151488, 154109,
    103347, 156963, 13,     220,    55515,  220,    53457,  11,     149878, 157728,
    172521, 11,     153697, 149878, 166491, 154627, 149920, 179436, 149879, 158117,
    188182, 82,     13,     154736, 154498, 169542, 149876, 150932, 149878, 151496,
    150033, 150112, 149876, 150011, 153200, 149921, 11,     149982, 149876, 152084,
    166491, 184714, 153417, 149971, 149879, 149876, 150932, 149920, 149878, 150971,
    182690, 149880, 152276, 149921, 150063, 149881, 149878, 161422, 11,     162247,
    156372, 13,     149897, 220,    53457,  166491, 149933, 186077, 329,    149880,
    158814, 1427,   150112, 149878, 151764, 166491, 149879, 149876, 150244, 150604,
    11,     149880, 149921, 149933, 150487, 149881, 157633, 149880, 155916, 149882,
    157360, 170850, 82,     13,     151119, 149876, 220,    71905,  15,     82,
    11,     150332, 175558, 150105, 162900, 149876, 150665, 11,     149880, 149876,
    150354, 149879, 149878, 150494, 150932, 176706, 149920, 149878, 151256, 156171,
    149882, 150033, 150112, 155476, 13,     68014,  43,     968,    133997, 82,
    150056, 157374, 149882, 152710, 149881, 155104, 13,     150271, 150710, 170850,
    154015, 149878, 176182, 150932, 11,     149878, 220,    36176,  149933, 149935,
    151183, 149882, 151968, 150011, 149920, 150818, 13,     150397, 150154, 150932,
    152607, 149878, 151930, 25,     149878, 152090, 149879, 152241, 107775, 11,
    182616, 82,     11,     149880, 160200, 13,     151373, 170850, 157769, 302,
    152091, 150710, 150482, 155428, 11,     150818, 154015, 150103, 150682, 152241,
    107775, 149880, 150126, 149878, 150317, 154036, 154310, 13,     150996, 76679,
    161959, 149879, 178194, 155655, 149876, 151930, 149879, 150154, 170850, 11,
    149880, 149878, 163696, 33912,  150180, 189459, 149876, 155428, 150422, 150085,
    150717, 150405, 149894, 149878, 168956, 1528,   153419, 13,     68014,  33517,
    279,    149878, 186077, 133997, 149933, 151435, 149880, 192024, 386,    150173,
    13,     220,    41302,  34895,  159225, 3800,   220,    33521,  82,     11,
    191769, 302,    220,    39723,  11,     176015, 149876, 158842, 957,    149890,
    156586, 149876, 166491, 11,     149880, 153006, 149876, 154046, 149881, 149878,
    150573, 150710, 151256, 151976, 13,     150432, 155482, 170850, 82,     150774,
    149920, 150812, 11,     150051, 158531, 154872, 150471, 163662, 149878, 167627,
    13,     166392, 1011,   155716, 166839, 149922, 149876, 152275, 11,     149880,
    151007, 157374, 149882, 151586, 11,     149882, 150546, 157518, 11,     149880,
    149882, 154458, 149876, 151333, 149887, 160343, 13,     157813, 220,    34492,
    34895,  220,    132918, 302,    180570, 34921,  149920, 220,    37519,  82,
    11,     151586, 279,    150063, 150079, 165488, 149890, 153753, 167627, 82,
    186125, 149882, 151273, 13,     68014,  80380,  149876, 220,    32211,  127375,
    156963, 11,     167933, 11,     151506, 220,    41186,  82,     11,     149880,
    151534, 171580, 165632, 153716, 149876, 151769, 151433, 13,     161991, 274,
    169167, 82,     163542, 149876, 182690, 11,     149880, 155075, 43538,  163542,
    149876, 220,    118570, 13,     155572, 170850, 82,     151841, 150654, 150471,
    156047, 154470, 149881, 150190, 11,     149880, 150136, 149952, 151818, 176222,
    82,     11,     160364, 82,     11,     149918, 150744, 150812, 76398,  13,
    166686, 149876, 151346, 178194, 150750, 152728, 13,     185451, 75384,  149951,
    155076, 11,     185224, 149951, 149908, 11,     149880, 149878, 162247, 157769,
    149894, 149878, 154036, 165000, 149884, 149878, 151090, 149890, 150093, 180570,
    264,    149951, 150546, 150471, 149878, 153729, 13,     198,
};
const p5_text = "HelloWorld! It's v4.10-2b, and WE'LL test x=1234567 at 09:30.\r\nPath: /us" ++
    "r/local/bin//tmp\r\n\r\n  Indented   line\twith\ttabs.\n\nCamelCaseXMLPars" ++
    "er vs. iPhone: DON'T stop, they're here!!\n";
const p5_ids = [_]u32{
    32269, 3402,   0,      150129, 6,      82,     149957, 19,     13,     68026,
    12,    17,     65,     11,     149880, 198548, 6,      145896, 150170, 149924,
    28,    70904,  81554,  22,     149922, 220,    68609,  25,     68120,  13,
    68247, 3079,   25,     196990, 4460,   14,     31167,  14,     2285,   145055,
    4995,  70392,  220,    149954, 4227,   302,    149859, 150264, 197,    378,
    197,   4338,   82,     13,     68014,  47554,  4474,   145992, 81082,  152416,
    13,    149900, 31329,  25,     199445, 6,      51,     151292, 11,     150051,
    6,     261,    150522, 70042,  198,
};
const prompts = [_]Case{
    .{ .text = p1_text, .ids = &p1_ids },
    .{ .text = p2_text, .ids = &p2_ids },
    .{ .text = p3_text, .ids = &p3_ids },
    .{ .text = p4_text, .ids = &p4_ids },
    .{ .text = p5_text, .ids = &p5_ids },
};
/// One case or more for each alternative of the regex.
const split_cases = [_]Case{
    .{ .text = "HelloWorld", .ids = &.{ 32269, 3402 } },
    .{ .text = "helloWorld", .ids = &.{ 32205, 3402 } },
    .{ .text = "HELLOWorld", .ids = &.{ 146066, 148284, 3402 } },
    .{ .text = "ABC", .ids = &.{146104} },
    .{ .text = "ABC's", .ids = &.{ 146104, 6, 82 } },
    .{ .text = "DON'T", .ids = &.{ 148122, 6, 51 } },
    .{ .text = "it's", .ids = &.{ 271, 6, 82 } },
    .{ .text = "It'S", .ids = &.{ 1256, 6, 50 } },
    .{ .text = "they're", .ids = &.{ 1177, 6, 261 } },
    .{ .text = "we've", .ids = &.{ 363, 6, 290 } },
    .{ .text = "I'm", .ids = &.{ 40, 6, 76 } },
    .{ .text = "you'll", .ids = &.{ 839, 6, 359 } },
    .{ .text = "he'd", .ids = &.{ 306, 6, 67 } },
    .{ .text = "x'y", .ids = &.{ 87, 6, 88 } },
    .{ .text = "'s", .ids = &.{ 6, 82 } },
    .{ .text = " 's", .ids = &.{ 196984, 82 } },
    .{ .text = "'hello", .ids = &.{ 6, 32205 } },
    .{ .text = "1", .ids = &.{16} },
    .{ .text = "12", .ids = &.{68040} },
    .{ .text = "123", .ids = &.{70904} },
    .{ .text = "1234", .ids = &.{ 70904, 19 } },
    .{ .text = "1234567", .ids = &.{ 70904, 81554, 22 } },
    .{ .text = "x1y", .ids = &.{ 87, 16, 88 } },
    .{ .text = "v2.0", .ids = &.{ 85, 17, 13, 15 } },
    .{ .text = "!", .ids = &.{0} },
    .{ .text = "!!!", .ids = &.{84950} },
    .{ .text = " !!", .ids = &.{171578} },
    .{ .text = "a!\n/b", .ids = &.{ 64, 0, 198, 14, 65 } },
    .{ .text = "!\r\n/x", .ids = &.{ 0, 68247, 14, 87 } },
    .{ .text = "//x", .ids = &.{ 145055, 87 } },
    .{ .text = "a//\n\nb", .ids = &.{ 64, 145055, 68014, 65 } },
    .{ .text = "#\n", .ids = &.{ 2, 198 } },
    .{ .text = "&&\r\r\nx", .ids = &.{ 145035, 201, 68247, 87 } },
    .{ .text = "\n", .ids = &.{198} },
    .{ .text = "a\n\nb", .ids = &.{ 64, 68014, 65 } },
    .{ .text = "a \n b", .ids = &.{ 64, 197045, 149963 } },
    .{ .text = "a\r\n\r\nb", .ids = &.{ 64, 70392, 65 } },
    .{ .text = " \t\n x", .ids = &.{ 220, 77928, 149924 } },
    .{ .text = "\n\n\n", .ids = &.{68019} },
    .{ .text = "a  b", .ids = &.{ 64, 220, 149963 } },
    .{ .text = "a   b", .ids = &.{ 64, 149859, 149963 } },
    .{ .text = "a \tb", .ids = &.{ 64, 220, 197, 65 } },
    .{ .text = "a ", .ids = &.{ 64, 220 } },
    .{ .text = "a  ", .ids = &.{ 64, 149859 } },
    .{ .text = " a", .ids = &.{149878} },
    .{ .text = "  a", .ids = &.{ 220, 149878 } },
    .{ .text = "\tHello", .ids = &.{ 197, 32269 } },
    .{ .text = "\t\tHello", .ids = &.{ 197, 197, 32269 } },
    .{ .text = "x \t", .ids = &.{ 87, 220, 197 } },
    .{ .text = "1 2", .ids = &.{ 16, 220, 17 } },
    .{ .text = "iPhone", .ids = &.{ 72, 31329 } },
    .{ .text = "CamelCaseXMLParser", .ids = &.{ 47554, 4474, 145992, 81082 } },
    .{ .text = "x=1", .ids = &.{ 87, 28, 16 } },
    .{ .text = "foo_bar", .ids = &.{ 32989, 62, 1206 } },
    .{ .text = "(Hello)", .ids = &.{ 7, 32269, 8 } },
    .{ .text = "\"Quote\"", .ids = &.{ 1, 32801, 1 } },
};
const chat_p1_ids = [_]u32{
    200002, 200004, 34182,  279,    154554, 150628, 25,     220,    15,     13,
    24,     200010, 200000, 200004, 371,    151451, 149879, 151194, 149884, 200010,
};
const chat_conversation_ids = [_]u32{
    200002, 200004, 1618,   156834, 13,    200010, 200002, 200004, 34182,  279,
    154554, 150628, 25,     220,    15,    13,     24,     200010, 200000, 200004,
    4896,   200010, 200001, 200004, 32269, 0,      200010, 200006, 200000, 200004,
    1775,   149884, 220,    17,     10,    17,     30,     200010,
};

// -- fixtures: file ---------------------------------------------------------

/// The prefix of this size holds the metadata and the tensor table of the file.
/// A file with a longer header fails the parse as truncated.
const header_max = 32 << 20;

/// The vocab of the file, or a skip when the models directory or the file is absent. It parses a
/// prefix of the file, because the loader refuses an architecture it cannot run.
fn loadVocab(arena: std.mem.Allocator) !vocab_mod.Vocab {
    const io = std.testing.io;
    const root = std.testing.environ.getAlloc(arena, "ZIGFERENCER_MODELS_DIR") catch |err|
        switch (err) {
            error.EnvironmentVariableMissing => return error.SkipZigTest,
            else => return err,
        };
    const path = try std.Io.Dir.path.join(arena, &.{ root, model_dir, model_file });
    const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return error.SkipZigTest;
    defer file.close(io);

    const prefix = try arena.alloc(u8, header_max);
    const n = try file.readPositionalAll(io, prefix, 0);
    const parsed = try parser.parse(arena, prefix[0..n]);
    return vocab_mod.buildFromParsed(arena, parsed);
}

fn expectIds(vocab: *const vocab_mod.Vocab, cases: []const Case) !void {
    const gpa = std.testing.allocator;
    for (cases, 0..) |c, i| {
        errdefer std.debug.print("case {d} failed: {s}\n", .{ i, c.text });
        const ids = try bpe.encodeAlloc(vocab, gpa, c.text, true);
        defer gpa.free(ids);

        try std.testing.expectEqualSlices(u32, c.ids, ids);
    }
}

// -- tests ------------------------------------------------------------------

test "inkling2 pre-tokenizer matches the reference ids on the prompts and the split cases" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const vocab = try loadVocab(arena_state.allocator());
    try std.testing.expectEqual(vocab_mod.PreType.inkling2, vocab.pre);
    try std.testing.expect(vocab.ignore_merges);
    try std.testing.expect(!vocab.add_bos);
    try expectIds(&vocab, &prompts);
    try expectIds(&vocab, &split_cases);
}

test "the inkling chat wraps encode to the reference ids of the hand render" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const vocab = try loadVocab(arena);

    const msgs = [_]chat.Message{
        .{ .role = .system, .content = "Be brief." },
        .{ .role = .user, .content = "Hi" },
        .{ .role = .assistant, .content = "Hello!" },
        .{ .role = .user, .content = "What is 2+2?" },
    };
    const Wrap = struct { prompt: chat.Prompt, ids: []const u32 };
    const wraps = [_]Wrap{
        .{ .prompt = try chat.promptAlloc(arena, .inkling, p1_text), .ids = &chat_p1_ids },
        .{
            .prompt = try chat.promptMessagesAlloc(arena, .inkling, &msgs),
            .ids = &chat_conversation_ids,
        },
    };
    for (&wraps) |*w| {
        const text = w.prompt.text;
        const ids = try bpe.encodePromptAlloc(&vocab, arena, text, w.prompt.plain(), true);
        try std.testing.expectEqualSlices(u32, w.ids, ids);
    }

    // The one reply of the conversation ends with the end-of-sequence id of the file.
    const eos = vocab.eos_id;
    try std.testing.expectEqual(1, std.mem.count(u32, &chat_conversation_ids, &.{eos}));
}
