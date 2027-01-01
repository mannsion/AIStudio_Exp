import { app } from "../../../scripts/app.js";

app.registerExtension({
  name: "AIStudio.SDXLInputLabels",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "CLIPTextEncodeSDXL") return;
    const draw = nodeType.prototype.onDrawForeground;
    nodeType.prototype.onDrawForeground = function (ctx) {
      const result = draw?.apply(this, arguments);
      if (this.flags?.collapsed) return result;
      ctx.save();
      ctx.font = "14px sans-serif";
      ctx.fillStyle = "#eeeeee";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      for (const name of ["text_g", "text_l"]) {
        const index = this.inputs?.findIndex((input) => input.name === name);
        if (index === undefined || index < 0 || this.inputs[index].link == null) continue;
        const position = this.getConnectionPos(true, index);
        ctx.fillText(name, position[0] - this.pos[0] + 16, position[1] - this.pos[1]);
      }
      ctx.restore();
      return result;
    };
  },
});
