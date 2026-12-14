-- Native-core WRAM oracle dumper for ALttP LSMV under lsnes + bsnes v085.
--
-- Reads ALttP WRAM ($7E0000 base), emits proof.json, events.jsonl,
-- room_timeline.csv, dump_log.txt, and (when series_stride > 0) series.jsonl.
--
-- Configuration: ALTTP_ORACLE_FLAGS=/path/to/oracle_flags.txt (or oracle_flags.txt
-- next to this script / in cwd). Keys:
--   out_dir=...  early_exit=0|1  max_frames=270000
--   series_stride=1  series_start=0  playback_speed=turbo

local WRAM = 0x7E0000
local TRUST_RAM_AFTER = 120

-- ALttP WRAM offsets (matching snes/alttp/ram.py and snesrev/zelda3).
local ADDR_MODE = 0x0010
local ADDR_SUB = 0x0011
local ADDR_FRAME_COUNTER = 0x001A
local ADDR_INDOORS = 0x001B
local ADDR_Y = 0x0020
local ADDR_X = 0x0022
local ADDR_Y_SUB = 0x002A
local ADDR_X_SUB = 0x002B
local ADDR_DIR = 0x002F
local ADDR_LINK_STATE = 0x005D
local ADDR_SCREEN_ID = 0x008A
local ADDR_ROOM_ID = 0x00A0
local ADDR_FLOOR = 0x00A4
local ADDR_LAYER = 0x00EE
local ADDR_JOY1H = 0x00F0
local ADDR_JOY1L = 0x00F2
local ADDR_DUNGEON_ID = 0x040C
local ADDR_DARK_WORLD = 0x0FFF
local ADDR_ROOM_FLAGS = 0xF000
local ADDR_BOW = 0xF340
local ADDR_LAMP = 0xF34A
local ADDR_GLOVES = 0xF354
local ADDR_BOOTS = 0xF355
local ADDR_FLIPPERS = 0xF356
local ADDR_PEARL = 0xF357
local ADDR_SWORD = 0xF359
local ADDR_BIG_KEY = 0xF366
local ADDR_MAX_HP = 0xF36C
local ADDR_HP = 0xF36D
local ADDR_KEYS = 0xF36F
local ADDR_PENDANTS = 0xF374
local ADDR_CRYSTALS = 0xF37A
local ADDR_PROGRESS = 0xF3C5
local ADDR_PROGRESS_FLAGS = 0xF3C6
local ADDR_FOLLOWER = 0xF3CC

-- Precompute SNES-12 (BYsSudlrAXLR) bit lookup tables from ALttP $F0/$F2.
-- $F0 bits 7..0 = B Y s S u d l r; $F2 bits 7..4 = A X L R.
local PAD_HI_LUT = {}
local PAD_LO_LUT = {}
for b = 0, 255 do
  local m_hi = 0
  for i = 0, 7 do
    if math.floor(b / 2^(7 - i)) % 2 == 1 then
      m_hi = m_hi + 2^i
    end
  end
  PAD_HI_LUT[b] = m_hi
  local m_lo = 0
  for i = 0, 3 do
    if math.floor(b / 2^(7 - i)) % 2 == 1 then
      m_lo = m_lo + 2^(8 + i)
    end
  end
  PAD_LO_LUT[b] = m_lo
end

local function band(a, b)
  if bit and bit.band then
    return bit.band(a, b)
  end
  a = math.floor(a) % 65536
  b = math.floor(b) % 65536
  local res, bv = 0, 1
  for _ = 0, 15 do
    if a % 2 == 1 and b % 2 == 1 then
      res = res + bv
    end
    a = math.floor(a / 2)
    b = math.floor(b / 2)
    bv = bv * 2
  end
  return res
end

local function dirname(path)
  if not path then return nil end
  return path:match("^(.*)/[^/]+$") or path:match("^(.*)\\[^\\]+$")
end

local function json_str(s)
  return tostring(s or ""):gsub("\\", "\\\\"):gsub('"', '\\"'):gsub("\n", " ")
end

local script_path = nil
if debug and debug.getinfo then
  local info = debug.getinfo(1, "S")
  if info and info.source then
    script_path = info.source:gsub("^@", "")
  end
end

local out_dir = os.getenv("ALTTP_ORACLE_OUT_DIR") or "."
local early_exit = (os.getenv("ALTTP_ORACLE_EARLY_EXIT") or "0") ~= "0"
local max_frames = tonumber(os.getenv("ALTTP_ORACLE_MAX_FRAMES")) or 270000
local series_stride = tonumber(os.getenv("ALTTP_ORACLE_SERIES_STRIDE")) or 1
local series_start = tonumber(os.getenv("ALTTP_ORACLE_SERIES_START")) or 0
local playback_speed = os.getenv("ALTTP_ORACLE_PLAYBACK_SPEED") or "turbo"

local function apply_flags(path)
  if not path or path == "" then return end
  local f = io.open(path, "r")
  if not f then return end
  for line in f:lines() do
    local k, v = line:match("^([%w_]+)=(.*)$")
    if k == "out_dir" and v ~= "" then
      out_dir = v
    elseif k == "early_exit" then
      early_exit = (v ~= "0")
    elseif k == "max_frames" then
      max_frames = tonumber(v) or max_frames
    elseif k == "series_stride" then
      series_stride = tonumber(v) or series_stride
    elseif k == "series_start" then
      series_start = tonumber(v) or series_start
    elseif k == "playback_speed" and v ~= "" then
      playback_speed = v
    end
  end
  f:close()
end

if script_path then
  local sd = dirname(script_path)
  if sd then apply_flags(sd .. "/oracle_flags.txt") end
end
apply_flags("oracle_flags.txt")
apply_flags(os.getenv("ALTTP_ORACLE_FLAGS"))

local function ru8(addr)
  return memory.readbyte(WRAM + addr)
end

local function ru16(addr)
  return memory.readword(WRAM + addr)
end

local function frame_now()
  if movie and movie.currentframe then
    return movie.currentframe()
  end
  return 0
end

local log_fh = assert(io.open(out_dir .. "/dump_log.txt", "w"))
local events_fh = assert(io.open(out_dir .. "/events.jsonl", "w"))
local timeline_fh = assert(io.open(out_dir .. "/room_timeline.csv", "w"))
local series_fh = nil
if series_stride > 0 then
  series_fh = assert(io.open(out_dir .. "/series.jsonl", "w"))
end
timeline_fh:write("frame,kind,indoors,dark_world,room_id,screen_id,mode,sub,x,y,hp,sword,lamp,pendants,crystals,progress,follower\n")

local function log(msg)
  local line = string.format("[%d] %s", frame_now(), msg)
  if log_fh then
    log_fh:write(line .. "\n")
    log_fh:flush()
  end
end

local function emit(kind, payload)
  if not events_fh then return end
  local parts = { string.format('"frame":%d', frame_now()), string.format('"kind":"%s"', kind) }
  if payload then
    for k, v in pairs(payload) do
      if type(v) == "number" then
        parts[#parts + 1] = string.format('"%s":%s', k, tostring(v))
      else
        parts[#parts + 1] = string.format('"%s":"%s"', k, json_str(v))
      end
    end
  end
  events_fh:write("{" .. table.concat(parts, ",") .. "}\n")
  events_fh:flush()
end

local function csv_row(kind, s)
  if not timeline_fh then return end
  timeline_fh:write(string.format(
    "%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
    frame_now(), kind, s.indoors, s.dark_world, s.room_id, s.screen_id,
    s.mode, s.sub, s.x, s.y, s.hp, s.sword, s.lamp, s.pendants, s.crystals,
    s.progress, s.follower
  ))
  timeline_fh:flush()
end

local function snapshot()
  local room_id = ru16(ADDR_ROOM_ID)
  local room_slot = band(room_id, 0x01FF)
  local pad = PAD_HI_LUT[ru8(ADDR_JOY1H)] + PAD_LO_LUT[ru8(ADDR_JOY1L)]
  return {
    mode = ru8(ADDR_MODE),
    sub = ru8(ADDR_SUB),
    indoors = ru8(ADDR_INDOORS),
    room_id = room_id,
    screen_id = ru8(ADDR_SCREEN_ID),
    dark_world = ru8(ADDR_DARK_WORLD),
    dungeon_id = ru8(ADDR_DUNGEON_ID),
    floor = ru8(ADDR_FLOOR),
    layer = ru8(ADDR_LAYER),
    x = ru16(ADDR_X),
    x_sub = ru8(ADDR_X_SUB),
    y = ru16(ADDR_Y),
    y_sub = ru8(ADDR_Y_SUB),
    dir = ru8(ADDR_DIR),
    link_state = ru8(ADDR_LINK_STATE),
    hp = ru8(ADDR_HP),
    max_hp = ru8(ADDR_MAX_HP),
    sword = ru8(ADDR_SWORD),
    lamp = ru8(ADDR_LAMP),
    boots = ru8(ADDR_BOOTS),
    gloves = ru8(ADDR_GLOVES),
    flippers = ru8(ADDR_FLIPPERS),
    pearl = ru8(ADDR_PEARL),
    bow = ru8(ADDR_BOW),
    keys = ru8(ADDR_KEYS),
    big_key = ru16(ADDR_BIG_KEY),
    pendants = ru8(ADDR_PENDANTS),
    crystals = ru8(ADDR_CRYSTALS),
    progress = ru8(ADDR_PROGRESS),
    progress_flags = ru8(ADDR_PROGRESS_FLAGS),
    follower = ru8(ADDR_FOLLOWER),
    frame_counter = ru8(ADDR_FRAME_COUNTER),
    room_flags = ru16(ADDR_ROOM_FLAGS + 2 * room_slot),
    pad = pad,
  }
end

local CRYSTAL_BITS = {
  { name = "crystal_1_pod", mask = 0x02 },
  { name = "crystal_2_swamp", mask = 0x10 },
  { name = "crystal_3_skull", mask = 0x40 },
  { name = "crystal_4_thieves", mask = 0x20 },
  { name = "crystal_5_ice", mask = 0x04 },
  { name = "crystal_6_mire", mask = 0x01 },
  { name = "crystal_7_tr", mask = 0x08 },
}

local milestones = {
  first_control_frame = nil,
  lamp_frame = nil,
  sword_frame = nil,
  zelda_follower_frame = nil,
  sanctuary_enter_frame = nil,
  sanctuary_clear_frame = nil,
  eastern_pendant_frame = nil,
  desert_pendant_frame = nil,
  hera_pendant_frame = nil,
  master_sword_frame = nil,
  tempered_sword_frame = nil,
  gold_sword_frame = nil,
  agahnim_frame = nil,
  crystal_1_pod_frame = nil,
  crystal_2_swamp_frame = nil,
  crystal_3_skull_frame = nil,
  crystal_4_thieves_frame = nil,
  crystal_5_ice_frame = nil,
  crystal_6_mire_frame = nil,
  crystal_7_tr_frame = nil,
  all_crystals_frame = nil,
  ganon_room_frame = nil,
  triforce_frame = nil,
  credits_frame = nil,
}

local unique_rooms = {}
local unique_room_count = 0
local unique_screens = {}
local unique_screen_count = 0

local last_loc_key = nil
local last_items_key = nil
local last_pendants = -1
local last_crystals = -1
local last_progress = -1
local last_follower = -1
local green = false
local finished = false
local last_tick_f = -1

local function fmt_opt(v)
  return v and tostring(v) or "null"
end

local function write_proof(status, reason)
  local s = snapshot()
  local mlen = (movie and movie.framecount and movie.framecount()) or 0
  local fh = io.open(out_dir .. "/proof.json", "w")
  if not fh then
    log("ERROR: cannot write proof.json")
    return
  end
  fh:write("{\n")
  fh:write(string.format('  "status": "%s",\n', status))
  fh:write(string.format('  "reason": "%s",\n', json_str(reason)))
  fh:write('  "source": "lsnes_alttp_oracle",\n')
  fh:write('  "core": "bsnes v085 (Compatibility core)",\n')
  fh:write(string.format('  "frame": %d,\n', frame_now()))
  fh:write(string.format('  "movie_length": %d,\n', mlen))
  fh:write(string.format('  "out_dir": "%s",\n', json_str(out_dir)))
  fh:write(string.format('  "unique_rooms": %d,\n', unique_room_count))
  fh:write(string.format('  "unique_screens": %d,\n', unique_screen_count))
  local mkeys = {
    "first_control_frame", "lamp_frame", "sword_frame", "zelda_follower_frame",
    "sanctuary_enter_frame", "sanctuary_clear_frame",
    "eastern_pendant_frame", "desert_pendant_frame", "hera_pendant_frame",
    "master_sword_frame", "tempered_sword_frame", "gold_sword_frame",
    "agahnim_frame",
    "crystal_1_pod_frame", "crystal_2_swamp_frame", "crystal_3_skull_frame",
    "crystal_4_thieves_frame", "crystal_5_ice_frame", "crystal_6_mire_frame",
    "crystal_7_tr_frame", "all_crystals_frame",
    "ganon_room_frame", "triforce_frame", "credits_frame",
  }
  fh:write('  "milestones": {\n')
  for i, k in ipairs(mkeys) do
    local comma = (i < #mkeys) and "," or ""
    fh:write(string.format('    "%s": %s%s\n', k, fmt_opt(milestones[k]), comma))
  end
  fh:write("  },\n")
  fh:write(string.format('  "final_mode": %d,\n', s.mode))
  fh:write(string.format('  "final_sub": %d,\n', s.sub))
  fh:write(string.format('  "final_indoors": %d,\n', s.indoors))
  fh:write(string.format('  "final_dark_world": %d,\n', s.dark_world))
  fh:write(string.format('  "final_room_id": %d,\n', s.room_id))
  fh:write(string.format('  "final_screen_id": %d,\n', s.screen_id))
  fh:write(string.format('  "final_hp": %d,\n', s.hp))
  fh:write(string.format('  "final_max_hp": %d,\n', s.max_hp))
  fh:write(string.format('  "final_sword": %d,\n', s.sword))
  fh:write(string.format('  "final_pendants": %d,\n', s.pendants))
  fh:write(string.format('  "final_crystals": %d,\n', s.crystals))
  fh:write(string.format('  "final_progress": %d\n', s.progress))
  fh:write("}\n")
  fh:close()
  log("proof written status=" .. status .. " reason=" .. tostring(reason))
end

local function finish(status, reason)
  if finished then return end
  finished = true
  write_proof(status, reason)
  if series_fh then series_fh:close(); series_fh = nil end
  if events_fh then events_fh:close(); events_fh = nil end
  if timeline_fh then timeline_fh:close(); timeline_fh = nil end
  if log_fh then log_fh:close(); log_fh = nil end
  exec("quit-emulator")
end

local function update_milestones(f, s)
  if milestones.lamp_frame == nil and s.lamp > 0 then
    milestones.lamp_frame = f
    log("MILESTONE lamp=" .. tostring(s.lamp))
  end
  if milestones.sword_frame == nil and s.sword >= 1 then
    milestones.sword_frame = f
    log("MILESTONE fighter_sword")
  end
  if milestones.master_sword_frame == nil and s.sword >= 2 then
    milestones.master_sword_frame = f
    log("MILESTONE master_sword")
  end
  if milestones.tempered_sword_frame == nil and s.sword >= 3 and s.sword <= 4 then
    milestones.tempered_sword_frame = f
    log("MILESTONE tempered_sword")
  end
  if milestones.gold_sword_frame == nil and s.sword == 4 then
    milestones.gold_sword_frame = f
    log("MILESTONE gold_sword")
  end
  if milestones.zelda_follower_frame == nil and s.follower == 1 and s.sub == 0 then
    milestones.zelda_follower_frame = f
    log("MILESTONE zelda_follower")
  end
  if milestones.sanctuary_enter_frame == nil and s.indoors == 1 and s.dark_world == 0 and s.room_id == 0x0012 and s.mode == 0x07 then
    milestones.sanctuary_enter_frame = f
    log("MILESTONE sanctuary_enter")
  end
  if milestones.sanctuary_clear_frame == nil and s.progress >= 2 then
    milestones.sanctuary_clear_frame = f
    log("MILESTONE sanctuary_clear (progress=2)")
  end
  if milestones.eastern_pendant_frame == nil and band(s.pendants, 0x04) ~= 0 then
    milestones.eastern_pendant_frame = f
    log("MILESTONE eastern_pendant (Courage)")
  end
  if milestones.desert_pendant_frame == nil and band(s.pendants, 0x02) ~= 0 then
    milestones.desert_pendant_frame = f
    log("MILESTONE desert_pendant (Power)")
  end
  if milestones.hera_pendant_frame == nil and band(s.pendants, 0x01) ~= 0 then
    milestones.hera_pendant_frame = f
    log("MILESTONE hera_pendant (Wisdom)")
  end
  if milestones.agahnim_frame == nil and s.progress >= 3 then
    milestones.agahnim_frame = f
    log("MILESTONE agahnim_defeated (progress=3)")
  end
  for _, c in ipairs(CRYSTAL_BITS) do
    local key = c.name .. "_frame"
    if milestones[key] == nil and band(s.crystals, c.mask) ~= 0 then
      milestones[key] = f
      log("MILESTONE " .. c.name)
    end
  end
  if milestones.all_crystals_frame == nil and s.crystals == 0x7F then
    milestones.all_crystals_frame = f
    log("MILESTONE all_7_crystals")
  end
  if milestones.ganon_room_frame == nil and s.indoors == 1 and s.room_id == 0 and s.crystals == 0x7F and s.mode == 0x07 then
    milestones.ganon_room_frame = f
    log("MILESTONE ganon_room")
  end
  if milestones.triforce_frame == nil and s.mode == 0x19 then
    milestones.triforce_frame = f
    log("MILESTONE triforce_room")
    emit("triforce", { mode = s.mode, crystals = s.crystals, pendants = s.pendants })
    csv_row("triforce", s)
  end
  if milestones.credits_frame == nil and s.mode == 0x1A then
    milestones.credits_frame = f
    log("MILESTONE credits")
    emit("credits", { mode = s.mode, crystals = s.crystals, pendants = s.pendants })
    csv_row("credits", s)
  end
end

local function tick()
  if finished then return end
  local f = frame_now()
  if f == last_tick_f then return end
  last_tick_f = f

  local mlen = (movie and movie.framecount and movie.framecount()) or 0
  if f > max_frames then
    finish(green and "GREEN" or "PARTIAL", "max_frames reached")
    return
  end
  if mlen > 0 and f >= mlen and f > 0 then
    local cur_mode = ru8(ADDR_MODE)
    if cur_mode ~= 0x19 or milestones.credits_frame ~= nil or f >= mlen + 1500 then
      finish(green and "GREEN" or "PARTIAL", "movie end")
      return
    end
  end
  if f < TRUST_RAM_AFTER then
    return
  end

  local s = snapshot()

  if series_fh and f >= series_start and f % series_stride == 0 then
    series_fh:write(string.format(
      '{"frame":%d,"mode":%d,"sub":%d,"indoors":%d,"room_id":%d,"screen_id":%d,"dark_world":%d,"dungeon_id":%d,"floor":%d,"layer":%d,"x":%d,"x_sub":%d,"y":%d,"y_sub":%d,"dir":%d,"link_state":%d,"hp":%d,"max_hp":%d,"sword":%d,"lamp":%d,"boots":%d,"gloves":%d,"flippers":%d,"pearl":%d,"bow":%d,"keys":%d,"big_key":%d,"pendants":%d,"crystals":%d,"progress":%d,"progress_flags":%d,"follower":%d,"frame_counter":%d,"room_flags":%d,"pad":%d}\n',
      f, s.mode, s.sub, s.indoors, s.room_id, s.screen_id, s.dark_world,
      s.dungeon_id, s.floor, s.layer, s.x, s.x_sub, s.y, s.y_sub, s.dir,
      s.link_state, s.hp, s.max_hp, s.sword, s.lamp, s.boots, s.gloves,
      s.flippers, s.pearl, s.bow, s.keys, s.big_key, s.pendants, s.crystals,
      s.progress, s.progress_flags, s.follower, s.frame_counter, s.room_flags,
      s.pad
    ))
  end

  if milestones.first_control_frame == nil then
    if (s.mode == 0x07 or s.mode == 0x09) and s.sub == 0 then
      milestones.first_control_frame = f
      log(string.format(
        "first_control mode=0x%02X indoors=%d room=0x%04X screen=0x%02X xy=(%d,%d)",
        s.mode, s.indoors, s.room_id, s.screen_id, s.x, s.y
      ))
      emit("control", {
        mode = s.mode, indoors = s.indoors, room_id = s.room_id,
        screen_id = s.screen_id, x = s.x, y = s.y,
      })
      csv_row("control", s)
      last_pendants = s.pendants
      last_crystals = s.crystals
      last_progress = s.progress
      last_follower = s.follower
      last_items_key = string.format("%d:%d:%d:%d:%d:%d:%d:%d",
        s.sword, s.lamp, s.boots, s.gloves, s.flippers, s.pearl, s.bow, s.big_key)
    else
      return
    end
  end

  update_milestones(f, s)

  if s.mode == 0x07 or s.mode == 0x09 then
    local loc_key
    if s.indoors ~= 0 then
      loc_key = string.format("I:%d:%d", s.dark_world, s.room_id)
    else
      loc_key = string.format("O:%d:%d", s.dark_world, s.screen_id)
    end
    if loc_key ~= last_loc_key then
      last_loc_key = loc_key
      if s.indoors ~= 0 then
        if unique_rooms[s.room_id] == nil then
          unique_rooms[s.room_id] = f
          unique_room_count = unique_room_count + 1
        end
        emit("room_enter", {
          room_id = s.room_id, dark_world = s.dark_world, dungeon_id = s.dungeon_id,
          floor = s.floor, x = s.x, y = s.y,
        })
        csv_row("room_enter", s)
      else
        local ow_key = s.dark_world * 256 + s.screen_id
        if unique_screens[ow_key] == nil then
          unique_screens[ow_key] = f
          unique_screen_count = unique_screen_count + 1
        end
        emit("screen_enter", {
          screen_id = s.screen_id, dark_world = s.dark_world, x = s.x, y = s.y,
        })
        csv_row("screen_enter", s)
      end
    end
  end

  local items_key = string.format("%d:%d:%d:%d:%d:%d:%d:%d",
    s.sword, s.lamp, s.boots, s.gloves, s.flippers, s.pearl, s.bow, s.big_key)
  if items_key ~= last_items_key then
    last_items_key = items_key
    emit("item_gain", {
      sword = s.sword, lamp = s.lamp, boots = s.boots, gloves = s.gloves,
      flippers = s.flippers, pearl = s.pearl, bow = s.bow, big_key = s.big_key,
    })
    csv_row("item_gain", s)
  end

  if s.pendants ~= last_pendants then
    local prev = last_pendants
    last_pendants = s.pendants
    emit("pendant_gain", { prev = prev, pendants = s.pendants })
    csv_row("pendant_gain", s)
  end
  if s.crystals ~= last_crystals then
    local prev = last_crystals
    last_crystals = s.crystals
    emit("crystal_gain", { prev = prev, crystals = s.crystals })
    csv_row("crystal_gain", s)
  end
  if s.progress ~= last_progress then
    local prev = last_progress
    last_progress = s.progress
    emit("progress_change", { prev = prev, progress = s.progress })
    csv_row("progress_change", s)
  end
  if s.follower ~= last_follower then
    local prev = last_follower
    last_follower = s.follower
    emit("follower_change", { prev = prev, follower = s.follower })
    csv_row("follower_change", s)
  end

  if not green and (milestones.sanctuary_clear_frame ~= nil or milestones.sanctuary_enter_frame ~= nil) then
    green = true
    log("GREEN Sanctuary milestone reached")
    emit("green", {
      sanctuary_enter_frame = milestones.sanctuary_enter_frame or -1,
      sanctuary_clear_frame = milestones.sanctuary_clear_frame or -1,
      sword_frame = milestones.sword_frame or -1,
      zelda_follower_frame = milestones.zelda_follower_frame or -1,
    })
    write_proof("GREEN", "sanctuary milestone")
    if early_exit then
      finish("GREEN", "early exit after sanctuary milestone")
      return
    end
  end

  if f > 0 and f % 10000 == 0 then
    log(string.format(
      "heartbeat mode=0x%02X indoors=%d dw=%d room=0x%04X scr=0x%02X rooms=%d scrs=%d sw=%d pend=0x%02X crys=0x%02X prog=%d",
      s.mode, s.indoors, s.dark_world, s.room_id, s.screen_id,
      unique_room_count, unique_screen_count, s.sword, s.pendants, s.crystals, s.progress
    ))
  end
end

function on_frame_emulated()
  tick()
end

function on_quit()
  if not finished and frame_now() >= 2 then
    write_proof(green and "GREEN" or "PARTIAL", "lsnes quit")
  end
end

log("lsnes_dump_alttp.lua start out_dir=" .. out_dir)
log("early_exit=" .. tostring(early_exit) .. " max_frames=" .. tostring(max_frames) .. " series_stride=" .. tostring(series_stride))
log("movie.framecount=" .. tostring((movie and movie.framecount and movie.framecount()) or 0))
emit("start", { out_dir = out_dir, max_frames = max_frames, series_stride = series_stride })

exec("enable-sound off")
exec("set-speed " .. playback_speed)
exec("clear-pause-on-end")
exec("unpause-emulator")
