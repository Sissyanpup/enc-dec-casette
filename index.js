// Encoder
const input = "Hello";
const buffer = new Buffer.from(input);
const base64Converted = buffer.toString("base64");
console.log(base64Converted);

const original = buffer.toString("ascii");
console.log("original ascii = ", original);
