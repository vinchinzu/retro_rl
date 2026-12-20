-- FCEUX side of retro_harness.nes_tas.reference. Arguments come from the environment:
-- TAS_OUT (absolute path), TAS_FRAMES, TAS_SHOTS (screenshots spread over the run).
-- Each frame appends one lag byte and the 2 KiB of RAM; screenshots go to TAS_OUT.gd.
local path = os.getenv("TAS_OUT")
local out = assert(io.open(path, "wb"))
local last = tonumber(os.getenv("TAS_FRAMES"))
local shots = tonumber(os.getenv("TAS_SHOTS") or "0")
local every = shots > 0 and math.max(1, math.floor(last / shots)) or last + 1
local pics = assert(io.open(path .. ".gd", "wb"))
emu.speedmode("maximum")
for i = 1, last do
  emu.frameadvance()
  out:write(string.char(emu.lagged() and 1 or 0), memory.readbyterange(0, 0x800))
  if i % every == 0 then pics:write(gui.gdscreenshot()) end
end
out:close()
pics:close()
os.exit(0)
